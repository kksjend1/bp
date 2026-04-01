#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from openpilot.tools.lib.logreader import LogReader
from openpilot.tools.lib.framereader import FrameReader
from msgq.visionipc import VisionIpcServer, VisionIpcClient, VisionStreamType

from openpilot.selfdrive.modeld.models.commonmodel_pyx import CLContext
from openpilot.selfdrive.modeld.modeld import ModelState, ModelStateRKNN


REALDATA_ROOT = Path("/data/media/0/realdata")
OUT_ROOT_DEFAULT = Path("/data/openpilot/selfdrive/modeld/testdata/blip_audit_direct")


@dataclass(frozen=True)
class Thresholds:
  y20_jump_m: float = 0.7
  hs_norm_drop_ratio: float = 0.25
  lead_absmax: float = 120.0


def _is_segment_dir(p: Path) -> bool:
  return p.is_dir() and p.name.count("--") >= 2 and not p.name.endswith("--boot")


def list_segments(root: Path) -> list[Path]:
  segs = [p for p in root.iterdir() if _is_segment_dir(p)]
  def k(p: Path) -> tuple[str, int]:
    parts = p.name.split("--")
    seg_i = int(parts[-1]) if parts[-1].isdigit() else 0
    return ("--".join(parts[:-1]), seg_i)
  return sorted(segs, key=k)


def y_at_20m_from_outputs(outputs: dict[str, np.ndarray]) -> float | None:
  # Prefer parsed plan if present; fall back to modelV2-like position arrays not available here.
  plan = outputs.get("plan", None)
  if plan is None:
    return None
  # plan: (1, 33, ?), Plan.POSITION starts with x,y
  x = np.asarray(plan[0, :, 0], dtype=np.float64)
  y = np.asarray(plan[0, :, 1], dtype=np.float64)
  if x.size < 3 or y.size != x.size or not np.all(np.diff(x) >= 0):
    return None
  if 20.0 < x[0] or 20.0 > x[-1]:
    return None
  return float(np.interp(20.0, x, y))


def hidden_state_norm_from_outputs(outputs: dict[str, np.ndarray]) -> float | None:
  hs = outputs.get("hidden_state", None)
  if hs is None:
    return None
  return float(np.linalg.norm(np.asarray(hs, dtype=np.float64).reshape(-1), ord=2))


def lead_absmax_from_outputs(outputs: dict[str, np.ndarray]) -> float | None:
  leads = outputs.get("leadsV3", None)
  if leads is None:
    return None
  arr = np.asarray(leads, dtype=np.float64).reshape(-1)
  if arr.size == 0:
    return None
  return float(np.max(np.abs(arr)))


def compute_metrics(rows: list[dict[str, Any]], thresholds: Thresholds) -> dict[str, Any]:
  y20 = [r["y20"] for r in rows]
  hs = [r["hs_norm"] for r in rows]
  lead = [r["lead_absmax"] for r in rows]

  def diffs(x: list[float | None]) -> list[float | None]:
    out: list[float | None] = [None]
    for i in range(1, len(x)):
      if x[i] is None or x[i-1] is None:
        out.append(None)
      else:
        out.append(float(x[i] - x[i-1]))
    return out

  dy20 = diffs(y20)
  dhs = diffs(hs)

  y20_blips = [i for i, d in enumerate(dy20) if d is not None and abs(d) >= thresholds.y20_jump_m]
  lead_blips = [i for i, v in enumerate(lead) if v is not None and v >= thresholds.lead_absmax]
  hs_blips = []
  for i in range(1, len(hs)):
    a, b = hs[i-1], hs[i]
    if a is None or b is None:
      continue
    if a > 1e-6 and (b / a) <= thresholds.hs_norm_drop_ratio:
      hs_blips.append(i)

  return {
    "n": len(rows),
    "blips": {"y20_jump_idx": y20_blips, "hs_collapse_idx": hs_blips, "lead_saturate_idx": lead_blips},
    "thresholds": thresholds.__dict__,
  }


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

  def push(self, road_nv12: np.ndarray, wide_nv12: np.ndarray, frame_id: int, ts: int):
    # Avoid per-frame allocations: pass ndarray buffer directly (no .tobytes()).
    self.server.send(VisionStreamType.VISION_STREAM_ROAD, road_nv12, frame_id, ts, ts)
    self.server.send(VisionStreamType.VISION_STREAM_WIDE_ROAD, wide_nv12, frame_id, ts, ts)

  def recv(self):
    buf_road = self.client_road.recv(timeout_ms=100)
    buf_wide = self.client_wide.recv(timeout_ms=100)
    return buf_road, buf_wide


def run_segment(seg: Path, model: ModelState | ModelStateRKNN, vipc: OfflineVIPC,
                max_frames: int, thresholds: Thresholds) -> dict[str, Any]:
  fcamera = seg / "fcamera.hevc"
  ecamera = seg / "ecamera.hevc"
  if not fcamera.exists() or not ecamera.exists():
    raise FileNotFoundError("missing fcamera/ecamera")

  # Use identity warp for both cameras; we only care about backend-to-backend continuity deltas.
  T = np.eye(3, dtype=np.float32)

  # Get RHD from logs if available
  is_rhd = False
  try:
    for m in LogReader(str(seg / "rlog.zst")):
      if m.which() == "driverMonitoringState":
        is_rhd = bool(m.driverMonitoringState.isRHD)
        break
  except Exception:
    pass
  traffic = np.zeros(2, dtype=np.float32)
  traffic[int(is_rhd)] = 1.0

  # Keep caches tiny to avoid RSS growth across many segments.
  fr_road = FrameReader(str(fcamera), pix_fmt="nv12", loglevel="quiet", cache_size=2)
  fr_wide = FrameReader(str(ecamera), pix_fmt="nv12", loglevel="quiet", cache_size=2)

  rows: list[dict[str, Any]] = []
  n = min(fr_road.frame_count, fr_wide.frame_count)
  if max_frames > 0:
    n = min(n, max_frames)

  for i in range(n):
    road = fr_road.get(i)
    wide = fr_wide.get(i)
    ts = int(i * 50_000_000)  # 20Hz nominal; only used for bookkeeping
    vipc.push(road, wide, i, ts)
    buf_road, buf_wide = vipc.recv()
    if buf_road is None or buf_wide is None:
      continue

    bufs = {name: buf_wide if "big" in name else buf_road for name in model.vision_input_names}
    transforms = {name: T for name in model.vision_input_names}
    # ModelState expects a single-frame desire pulse vector (DESIRE_LEN,)
    inputs = {"desire_pulse": np.zeros(model.prev_desire.shape, dtype=np.float32),
              "traffic_convention": traffic}

    out = model.run(bufs, transforms, inputs, prepare_only=False, frame_id=i)
    if out is None:
      continue

    rows.append({
      "frame": i,
      "y20": y_at_20m_from_outputs(out),
      "hs_norm": hidden_state_norm_from_outputs(out),
      "lead_absmax": lead_absmax_from_outputs(out),
    })

  return {
    "segment": seg.name,
    "backend": type(model).__name__,
    "rows": rows,
    "metrics": compute_metrics(rows, thresholds),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description="Direct offline tinygrad vs RKNN blip audit (no process_replay).")
  parser.add_argument("--root", type=Path, default=REALDATA_ROOT)
  parser.add_argument("--out", type=Path, default=OUT_ROOT_DEFAULT)
  parser.add_argument("--backend", choices=("tinygrad", "rknn"), required=True)
  parser.add_argument("--segment", action="append", default=[],
                      help="Run only these segment dir names (repeatable). Overrides --max-segments.")
  parser.add_argument("--max-segments", type=int, default=1)
  parser.add_argument("--max-frames", type=int, default=400)
  parser.add_argument("--y20-jump-m", type=float, default=Thresholds.y20_jump_m)
  parser.add_argument("--hs-drop-ratio", type=float, default=Thresholds.hs_norm_drop_ratio)
  parser.add_argument("--lead-absmax", type=float, default=Thresholds.lead_absmax)
  args = parser.parse_args()

  thresholds = Thresholds(args.y20_jump_m, args.hs_drop_ratio, args.lead_absmax)
  if args.segment:
    segs = [args.root / s for s in args.segment]
  else:
    segs = list_segments(args.root)
    if args.max_segments > 0:
      segs = segs[:args.max_segments]

  args.out.mkdir(parents=True, exist_ok=True)
  out_jsonl = args.out / f"per_segment_{args.backend}.jsonl"
  out_sum = args.out / f"summary_{args.backend}.json"

  # Create shared OpenCL context + VIPC + model once to avoid leaking resources per segment.
  # FrameReader resolution is expected to be constant on-device.
  if not segs:
    raise SystemExit("No segments found")
  first = segs[0]
  fr0 = FrameReader(str(first / "fcamera.hevc"), pix_fmt="nv12", loglevel="quiet")
  cl = CLContext()
  os.environ["SEND_RAW_PRED"] = "1"
  if args.backend == "tinygrad":
    from tinygrad.runtime.ops_cl import set_external_cl_context
    set_external_cl_context(cl.context_ptr, cl.device_id_ptr, cl.queue_ptr)
    if "USE_RKNN" in os.environ:
      del os.environ["USE_RKNN"]
    model: ModelState | ModelStateRKNN = ModelState(cl)
  else:
    os.environ["USE_RKNN"] = "1"
    model = ModelStateRKNN(cl)
  vipc = OfflineVIPC(cl, fr0.w, fr0.h)

  agg = {"segments": 0, "frames": 0, "y20": 0, "hs": 0, "lead": 0}
  with out_jsonl.open("w") as f:
    for s in segs:
      t0 = time.monotonic()
      res = run_segment(s, model, vipc, args.max_frames, thresholds)
      dt = time.monotonic() - t0
      m = res["metrics"]["blips"]
      agg["segments"] += 1
      agg["frames"] += int(res["metrics"]["n"])
      agg["y20"] += len(m["y20_jump_idx"])
      agg["hs"] += len(m["hs_collapse_idx"])
      agg["lead"] += len(m["lead_saturate_idx"])
      f.write(json.dumps({"segment": res["segment"], "backend": res["backend"], "metrics": res["metrics"], "elapsed_s": dt}) + "\n")
      print(f"{s.name} {args.backend} frames={res['metrics']['n']} blips(y20={len(m['y20_jump_idx'])} hs={len(m['hs_collapse_idx'])} lead={len(m['lead_saturate_idx'])}) {dt:.1f}s")
      # Best-effort memory pressure relief between segments (KA2 can OOM-kill long sweeps).
      gc.collect()

  out_sum.write_text(json.dumps({"backend": args.backend, "aggregate": agg, "thresholds": thresholds.__dict__}, indent=2))
  print(f"Wrote {out_jsonl}")
  print(f"Wrote {out_sum}")


if __name__ == "__main__":
  main()

