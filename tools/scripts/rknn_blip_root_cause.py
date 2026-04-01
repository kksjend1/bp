#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from msgq.visionipc import VisionIpcServer, VisionIpcClient, VisionStreamType
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan
from openpilot.selfdrive.modeld.modeld import ModelState, ModelStateRKNN
from openpilot.selfdrive.modeld.models.commonmodel_pyx import CLContext
from openpilot.tools.lib.framereader import FrameReader
from openpilot.tools.lib.logreader import LogReader

KA2_MODEL_X_OFFSET_PIX = -10.0


@dataclass(frozen=True)
class BlipThresholds:
  plan_y20_jump: float = 0.70
  lane_center_y20_jump: float = 0.30
  lead_x_jump: float = 8.0


def _interp_at(x: np.ndarray, y: np.ndarray, d: float) -> float | None:
  if x.size < 2 or y.size != x.size:
    return None
  if not np.all(np.diff(x) >= 0):
    return None
  if d < float(x[0]) or d > float(x[-1]):
    return None
  return float(np.interp(d, x, y))


def _segment_meta(seg: Path) -> tuple[str, str, np.ndarray]:
  dev = "tici"
  sensor = "ox03c10"
  rpy = np.zeros(3, dtype=np.float32)
  for lp in [seg / "qlog.zst", seg / "rlog.zst", seg / "qlog", seg / "rlog"]:
    if not lp.exists():
      continue
    for m in LogReader(str(lp)):
      w = m.which()
      if w == "deviceState":
        dev = str(m.deviceState.deviceType)
      elif w == "roadCameraState":
        sensor = str(m.roadCameraState.sensor)
      elif w == "liveCalibration":
        vals = list(m.liveCalibration.rpyCalib)
        if len(vals) >= 3:
          rpy = np.asarray(vals[:3], dtype=np.float32)
          return dev, sensor, rpy
    return dev, sensor, rpy
  return dev, sensor, rpy


class OfflineVIPC:
  def __init__(self, cl: CLContext, w: int, h: int):
    self.server = VisionIpcServer("camerad")
    size = w * h * 3 // 2
    stride = w
    uv_offset = w * h
    self.server.create_buffers_with_sizes(VisionStreamType.VISION_STREAM_ROAD, 2, w, h, size, stride, uv_offset)
    self.server.create_buffers_with_sizes(VisionStreamType.VISION_STREAM_WIDE_ROAD, 2, w, h, size, stride, uv_offset)
    self.server.start_listener()

    self.client_road = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_ROAD, True, cl)
    self.client_wide = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, True, cl)
    while not self.client_road.connect(False):
      time.sleep(0.01)
    while not self.client_wide.connect(False):
      time.sleep(0.01)

  def push(self, road_nv12: np.ndarray, wide_nv12: np.ndarray, frame_id: int, ts: int) -> None:
    self.server.send(VisionStreamType.VISION_STREAM_ROAD, road_nv12, frame_id, ts, ts)
    self.server.send(VisionStreamType.VISION_STREAM_WIDE_ROAD, wide_nv12, frame_id, ts, ts)

  def recv(self):
    return self.client_road.recv(timeout_ms=100), self.client_wide.recv(timeout_ms=100)


def _make_model(backend: str, cl: CLContext, guard_enabled: bool):
  if backend == "tinygrad":
    from tinygrad.runtime.ops_cl import set_external_cl_context
    set_external_cl_context(cl.context_ptr, cl.device_id_ptr, cl.queue_ptr)
    os.environ.pop("USE_RKNN", None)
    return ModelState(cl)
  os.environ["USE_RKNN"] = "1"
  os.environ["RKNN_BLIP_GUARD"] = "1" if guard_enabled else "0"
  return ModelStateRKNN(cl)


def _vision_slice_norm_diffs(model: Any, curr: np.ndarray, prev: np.ndarray | None) -> dict[str, float]:
  out: dict[str, float] = {}
  if prev is None:
    return out
  for k in ("lane_lines", "lane_lines_prob", "lead", "lead_prob", "hidden_state"):
    s = model.vision_output_slices.get(k, None)
    if s is None:
      continue
    out[k] = float(np.linalg.norm((curr[s] - prev[s]).astype(np.float64)))
  return out


def _extract_signals(out: dict[str, np.ndarray]) -> dict[str, float | None]:
  plan = np.asarray(out["plan"])[0]
  px = plan[:, Plan.POSITION.start]
  py = plan[:, Plan.POSITION.start + 1]
  plan_y20 = _interp_at(px.astype(np.float64), py.astype(np.float64), 20.0)

  xidx = np.asarray(ModelConstants.X_IDXS, dtype=np.float64)
  ll = np.asarray(out["lane_lines"])[0]
  l_y20 = _interp_at(xidx, ll[1, :, 0].astype(np.float64), 20.0)
  r_y20 = _interp_at(xidx, ll[2, :, 0].astype(np.float64), 20.0)
  lane_center_y20 = None if (l_y20 is None or r_y20 is None) else float(0.5 * (l_y20 + r_y20))

  lead = np.asarray(out["lead"])[0]
  lead_prob = np.asarray(out["lead_prob"])[0]
  lead0_prob = float(lead_prob[0])
  lead0_x = float(lead[0, 0, 0])
  lead0_y = float(lead[0, 0, 1])
  lead0_v = float(lead[0, 0, 2])

  return {
    "plan_y20": plan_y20,
    "lane_center_y20": lane_center_y20,
    "lead0_prob": lead0_prob,
    "lead0_x": lead0_x,
    "lead0_y": lead0_y,
    "lead0_v": lead0_v,
  }


def _delta(v: list[float | None], i: int) -> float | None:
  if i == 0 or v[i] is None or v[i - 1] is None:
    return None
  return float(v[i] - v[i - 1])  # type: ignore[arg-type]


def run_once(seg: Path, backend: str, guard_enabled: bool, max_frames: int = 0, capture_blip_inputs: bool = False) -> dict[str, Any]:
  fr_road = FrameReader(str(seg / "fcamera.hevc"), pix_fmt="nv12", loglevel="quiet", cache_size=2)
  fr_wide = FrameReader(str(seg / "ecamera.hevc"), pix_fmt="nv12", loglevel="quiet", cache_size=2)
  n = min(fr_road.frame_count, fr_wide.frame_count)
  if max_frames > 0:
    n = min(n, max_frames)

  dev, sensor, rpy = _segment_meta(seg)
  cam = DEVICE_CAMERAS.get((dev, sensor), DEVICE_CAMERAS[("tici", "ox03c10")])
  model_transform_main = get_warp_matrix(rpy, cam.fcam.intrinsics, False, x_offset_pix=KA2_MODEL_X_OFFSET_PIX).astype(np.float32)
  model_transform_extra = get_warp_matrix(rpy, cam.ecam.intrinsics, True, x_offset_pix=KA2_MODEL_X_OFFSET_PIX).astype(np.float32)

  cl = CLContext()
  model = _make_model(backend, cl, guard_enabled)
  vipc = OfflineVIPC(cl, fr_road.w, fr_road.h)

  traffic = np.array([1.0, 0.0], dtype=np.float32)
  rows: list[dict[str, Any]] = []
  prev_vision: np.ndarray | None = None
  captured_inputs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
  prev_lane_center: float | None = None
  prev_lead0_x: float | None = None
  th = BlipThresholds()
  for i in range(n):
    road = fr_road.get(i)
    wide = fr_wide.get(i)
    ts = int(i * 50_000_000)
    vipc.push(road, wide, i, ts)
    buf_road, buf_wide = vipc.recv()
    if buf_road is None or buf_wide is None:
      continue

    bufs = {name: buf_wide if "big" in name else buf_road for name in model.vision_input_names}
    transforms = {name: model_transform_extra if "big" in name else model_transform_main for name in model.vision_input_names}
    out = model.run(
      bufs,
      transforms,
      {"desire_pulse": np.zeros(model.prev_desire.shape, dtype=np.float32), "traffic_convention": traffic},
      prepare_only=False,
      frame_id=i,
    )
    if out is None:
      continue

    sig = _extract_signals(out)
    row: dict[str, Any] = {"frame": i, **sig}
    if backend == "rknn":
      curr_vision = model.vision_output.copy()
      row["vision_diffs"] = _vision_slice_norm_diffs(model, curr_vision, prev_vision)
      prev_vision = curr_vision
      if capture_blip_inputs:
        lane_now = row["lane_center_y20"]
        leadx_now = row["lead0_x"]
        lane_jump = (lane_now is not None and prev_lane_center is not None and abs(float(lane_now) - float(prev_lane_center)) >= th.lane_center_y20_jump)
        lead_jump = (leadx_now is not None and prev_lead0_x is not None and abs(float(leadx_now) - float(prev_lead0_x)) >= th.lead_x_jump and float(row["lead0_prob"]) > 0.5)
        if (lane_jump or lead_jump) and len(captured_inputs) < 40:
          img_np = model.frames["img"].buffer_from_cl(model.frames["img"].prepare(buf_road, model_transform_main.flatten())).reshape(model.vision_input_shapes["img"]).copy()
          big_np = model.frames["big_img"].buffer_from_cl(model.frames["big_img"].prepare(buf_wide, model_transform_extra.flatten())).reshape(model.vision_input_shapes["big_img"]).copy()
          captured_inputs[i] = (img_np, big_np)
        prev_lane_center = lane_now
        prev_lead0_x = leadx_now
    rows.append(row)

  # Mark blips
  th = BlipThresholds()
  plan = [r["plan_y20"] for r in rows]
  lane = [r["lane_center_y20"] for r in rows]
  leadx = [r["lead0_x"] for r in rows]
  leadp = [r["lead0_prob"] for r in rows]

  for idx, r in enumerate(rows):
    d_plan = _delta(plan, idx)
    d_lane = _delta(lane, idx)
    d_leadx = _delta(leadx, idx)
    r["d_plan_y20"] = d_plan
    r["d_lane_center_y20"] = d_lane
    r["d_lead0_x"] = d_leadx
    r["plan_blip"] = bool(d_plan is not None and abs(d_plan) >= th.plan_y20_jump)
    r["lane_blip"] = bool(d_lane is not None and abs(d_lane) >= th.lane_center_y20_jump)
    r["lead_blip"] = bool(d_leadx is not None and abs(d_leadx) >= th.lead_x_jump and leadp[idx] > 0.5)

  summary = {
    "backend": backend,
    "guard_enabled": guard_enabled,
    "frames": len(rows),
    "plan_blips": int(sum(1 for r in rows if r["plan_blip"])),
    "lane_blips": int(sum(1 for r in rows if r["lane_blip"])),
    "lead_blips": int(sum(1 for r in rows if r["lead_blip"])),
  }
  return {"summary": summary, "rows": rows, "captured_inputs": captured_inputs}


def _correlate_vision_spikes(rows: list[dict[str, Any]]) -> dict[str, Any]:
  keys = ("lane_lines", "lane_lines_prob", "lead", "lead_prob", "hidden_state")
  out: dict[str, Any] = {}
  blip_frames = {r["frame"] for r in rows if r.get("lane_blip") or r.get("lead_blip")}
  for k in keys:
    vals = [float(r.get("vision_diffs", {}).get(k, 0.0)) for r in rows]
    if not vals:
      continue
    thr = float(np.percentile(vals, 99))
    spike_frames = {rows[i]["frame"] for i, v in enumerate(vals) if v >= thr and i > 0}
    out[k] = {
      "p99_threshold": thr,
      "spike_count": len(spike_frames),
      "overlap_with_lane_or_lead_blips": len(spike_frames & blip_frames),
      "overlap_ratio": float(len(spike_frames & blip_frames) / max(len(blip_frames), 1)),
    }
  return out


def _determinism_check(rknn_run: dict[str, Any], trials: int, max_frames: int) -> dict[str, Any]:
  rows = rknn_run["rows"]
  captured_inputs: dict[int, tuple[np.ndarray, np.ndarray]] = rknn_run["captured_inputs"]
  blip_frames = [r["frame"] for r in rows if r.get("lane_blip") or r.get("lead_blip")]
  test_frames = [f for f in blip_frames if f in captured_inputs][:max_frames]
  if not test_frames:
    return {"tested_frames": [], "note": "no captured lane/lead blip frames found"}

  from openpilot.selfdrive.modeld.runners.driving_rknnmodel_pyx import DrivingRKNNRunnerCpp
  runner = DrivingRKNNRunnerCpp("/data/openpilot/selfdrive/modeld/models/driving_vision.rknn",
                                "/data/openpilot/selfdrive/modeld/models/driving_policy.rknn")

  results = []
  for f in test_frames:
    img, big = captured_inputs[f]
    outs = [runner.run_vision(img, big).reshape(-1).astype(np.float32) for _ in range(trials)]
    base = outs[0]
    max_abs = max(float(np.max(np.abs(o - base))) for o in outs[1:]) if len(outs) > 1 else 0.0
    mean_abs = float(np.mean([np.mean(np.abs(o - base)) for o in outs[1:]])) if len(outs) > 1 else 0.0
    results.append({"frame": int(f), "trials": trials, "max_abs_diff_vs_first": max_abs, "mean_abs_diff_vs_first": mean_abs})
  return {"tested_frames": results}


def main() -> None:
  p = argparse.ArgumentParser(description="Root-cause analyzer for RKNN lane/lead blips vs tinygrad")
  p.add_argument("--segment", default="/data/media/0/realdata/2026-03-31--07-40-39--0")
  p.add_argument("--out", default="/data/openpilot/selfdrive/modeld/testdata/blip_root_cause")
  p.add_argument("--backend", choices=("tinygrad", "rknn_guard_on", "rknn_guard_off", "all"), default="all")
  p.add_argument("--max-frames", type=int, default=0, help="0 means full segment")
  p.add_argument("--det-trials", type=int, default=5)
  p.add_argument("--det-max-frames", type=int, default=12)
  args = p.parse_args()

  out_dir = Path(args.out)
  out_dir.mkdir(parents=True, exist_ok=True)
  seg = Path(args.segment)

  os.environ["SEND_RAW_PRED"] = "1"
  if args.backend == "tinygrad":
    tg = run_once(seg, "tinygrad", guard_enabled=False, max_frames=args.max_frames)
    (out_dir / "tinygrad_rows.json").write_text(json.dumps(tg["rows"]))
    (out_dir / "tinygrad_summary.json").write_text(json.dumps(tg["summary"], indent=2))
    print(json.dumps(tg["summary"], indent=2))
    return
  if args.backend == "rknn_guard_on":
    rk_on = run_once(seg, "rknn", guard_enabled=True, max_frames=args.max_frames, capture_blip_inputs=False)
    (out_dir / "rknn_guard_on_rows.json").write_text(json.dumps(rk_on["rows"]))
    (out_dir / "rknn_guard_on_summary.json").write_text(json.dumps(rk_on["summary"], indent=2))
    (out_dir / "rknn_guard_on_corr.json").write_text(json.dumps(_correlate_vision_spikes(rk_on["rows"]), indent=2))
    print(json.dumps(rk_on["summary"], indent=2))
    return
  if args.backend == "rknn_guard_off":
    rk_off = run_once(seg, "rknn", guard_enabled=False, max_frames=args.max_frames, capture_blip_inputs=True)
    (out_dir / "rknn_guard_off_rows.json").write_text(json.dumps(rk_off["rows"]))
    (out_dir / "rknn_guard_off_summary.json").write_text(json.dumps(rk_off["summary"], indent=2))
    (out_dir / "rknn_guard_off_corr.json").write_text(json.dumps(_correlate_vision_spikes(rk_off["rows"]), indent=2))
    (out_dir / "rknn_guard_off_determinism.json").write_text(json.dumps(_determinism_check(rk_off, trials=args.det_trials, max_frames=args.det_max_frames), indent=2))
    print(json.dumps(rk_off["summary"], indent=2))
    return

  tg = run_once(seg, "tinygrad", guard_enabled=False, max_frames=args.max_frames)
  rk_on = run_once(seg, "rknn", guard_enabled=True, max_frames=args.max_frames, capture_blip_inputs=False)
  rk_off = run_once(seg, "rknn", guard_enabled=False, max_frames=args.max_frames, capture_blip_inputs=True)
  corr_on = _correlate_vision_spikes(rk_on["rows"])
  corr_off = _correlate_vision_spikes(rk_off["rows"])
  det = _determinism_check(rk_off, trials=args.det_trials, max_frames=args.det_max_frames)
  report = {
    "segment": seg.name,
    "tinygrad": tg["summary"],
    "rknn_guard_on": rk_on["summary"],
    "rknn_guard_off": rk_off["summary"],
    "guard_effect": {
      "plan_blips_delta_on_minus_off": rk_on["summary"]["plan_blips"] - rk_off["summary"]["plan_blips"],
      "lane_blips_delta_on_minus_off": rk_on["summary"]["lane_blips"] - rk_off["summary"]["lane_blips"],
      "lead_blips_delta_on_minus_off": rk_on["summary"]["lead_blips"] - rk_off["summary"]["lead_blips"],
    },
    "vision_spike_correlation_guard_on": corr_on,
    "vision_spike_correlation_guard_off": corr_off,
    "determinism_check": det,
  }
  (out_dir / "tinygrad_rows.json").write_text(json.dumps(tg["rows"]))
  (out_dir / "rknn_guard_on_rows.json").write_text(json.dumps(rk_on["rows"]))
  (out_dir / "rknn_guard_off_rows.json").write_text(json.dumps(rk_off["rows"]))
  (out_dir / "report.json").write_text(json.dumps(report, indent=2))
  print(json.dumps(report, indent=2))
  print(f"wrote {out_dir / 'report.json'}")


if __name__ == "__main__":
  main()
