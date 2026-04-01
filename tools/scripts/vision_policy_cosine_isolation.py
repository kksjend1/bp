#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from tinygrad.tensor import Tensor
from tinygrad.dtype import dtypes
from tinygrad.runtime.ops_cl import set_external_cl_context

from msgq.visionipc import VisionIpcServer, VisionIpcClient, VisionStreamType
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.selfdrive.modeld.modeld import (
  CLContext,
  InputQueues,
  KA2_MODEL_X_OFFSET_PIX,
  ModelConstants,
  ModelState,
  POLICY_RKNN_PATH,
  VISION_RKNN_PATH,
)
from openpilot.selfdrive.modeld.runners.driving_rknnmodel_pyx import DrivingRKNNRunnerCpp
from openpilot.tools.lib.framereader import FrameReader
from openpilot.tools.lib.logreader import LogReader


def cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
  aa = a.astype(np.float64).reshape(-1)
  bb = b.astype(np.float64).reshape(-1)
  na = np.linalg.norm(aa)
  nb = np.linalg.norm(bb)
  if na < eps and nb < eps:
    return 1.0
  if na < eps or nb < eps:
    return 0.0
  return float(np.dot(aa, bb) / (na * nb))


def get_segment_meta(seg: Path) -> tuple[str, str, np.ndarray, np.ndarray]:
  device_type = "tici"
  sensor = "ox03c10"
  rpy = np.zeros(3, dtype=np.float32)
  traffic = np.array([1.0, 0.0], dtype=np.float32)  # default LHD
  for lp in [seg / "qlog.zst", seg / "rlog.zst", seg / "qlog", seg / "rlog"]:
    if not lp.exists():
      continue
    for m in LogReader(str(lp)):
      which = m.which()
      if which == "deviceState":
        device_type = str(m.deviceState.deviceType)
      elif which == "roadCameraState":
        sensor = str(m.roadCameraState.sensor)
      elif which == "driverMonitoringState":
        is_rhd = bool(m.driverMonitoringState.isRHD)
        traffic[:] = 0.0
        traffic[int(is_rhd)] = 1.0
      elif which == "liveCalibration":
        vals = list(m.liveCalibration.rpyCalib)
        if len(vals) >= 3:
          rpy = np.asarray(vals[:3], dtype=np.float32)
          return device_type, sensor, rpy, traffic
    return device_type, sensor, rpy, traffic
  return device_type, sensor, rpy, traffic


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


def summarize(vals: list[float]) -> dict[str, Any]:
  arr = np.asarray(vals, dtype=np.float64)
  if arr.size == 0:
    return {"n": 0}
  return {
    "n": int(arr.size),
    "mean": float(np.mean(arr)),
    "p50": float(np.percentile(arr, 50)),
    "p95": float(np.percentile(arr, 95)),
    "min": float(np.min(arr)),
    "max": float(np.max(arr)),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description="Isolate vision vs policy divergence with cosine similarity.")
  parser.add_argument("--segment", default="/data/media/0/realdata/2026-03-31--07-40-39--0")
  parser.add_argument("--out", default="/data/openpilot/selfdrive/modeld/testdata/vision_policy_cosine")
  parser.add_argument("--max-frames", type=int, default=0, help="0 for full segment")
  args = parser.parse_args()

  seg = Path(args.segment)
  out_dir = Path(args.out)
  out_dir.mkdir(parents=True, exist_ok=True)

  # Ensure tinygrad and OpenCL share context as in modeld KA2 path.
  cl = CLContext()
  set_external_cl_context(cl.context_ptr, cl.device_id_ptr, cl.queue_ptr)

  # Tinygrad model object (for frame prep + parser + tinygrad vision/policy functions).
  os.environ["USE_RKNN"] = "0"
  tg = ModelState(cl)
  # RKNN C++ runner for direct vision/policy calls.
  rknn = DrivingRKNNRunnerCpp(str(VISION_RKNN_PATH), str(POLICY_RKNN_PATH))

  fr_road = FrameReader(str(seg / "fcamera.hevc"), pix_fmt="nv12", loglevel="quiet", cache_size=2)
  fr_wide = FrameReader(str(seg / "ecamera.hevc"), pix_fmt="nv12", loglevel="quiet", cache_size=2)
  n = min(fr_road.frame_count, fr_wide.frame_count)
  if args.max_frames > 0:
    n = min(n, args.max_frames)

  device_type, sensor, rpy, traffic = get_segment_meta(seg)
  cam = DEVICE_CAMERAS.get((device_type, sensor), DEVICE_CAMERAS[("tici", "ox03c10")])
  T_main = get_warp_matrix(rpy, cam.fcam.intrinsics, False, x_offset_pix=KA2_MODEL_X_OFFSET_PIX).astype(np.float32)
  T_extra = get_warp_matrix(rpy, cam.ecam.intrinsics, True, x_offset_pix=KA2_MODEL_X_OFFSET_PIX).astype(np.float32)

  vipc = OfflineVIPC(cl, fr_road.w, fr_road.h)

  # Tinygrad-driven policy queue for isolation test.
  np_inputs = {k: np.zeros(tg.policy_input_shapes[k], dtype=np.float32) for k in tg.policy_input_shapes}
  q = InputQueues(ModelConstants.MODEL_CONTEXT_FREQ, ModelConstants.MODEL_RUN_FREQ, ModelConstants.N_FRAMES)
  for k in ("desire_pulse", "features_buffer"):
    q.update_dtypes_and_shapes({k: np_inputs[k].dtype}, {k: np_inputs[k].shape})
  q.reset()
  prev_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)

  vision_rows: list[dict[str, Any]] = []
  policy_rows: list[dict[str, Any]] = []

  hs_slice = tg.vision_output_slices["hidden_state"]
  for i in range(n):
    road = fr_road.get(i)
    wide = fr_wide.get(i)
    ts = int(i * 50_000_000)
    vipc.push(road, wide, i, ts)
    buf_road, buf_wide = vipc.recv()
    if buf_road is None or buf_wide is None:
      continue

    # Prepare model inputs exactly like modeld transform path.
    img_cl = tg.frames["img"].prepare(buf_road, T_main.flatten())
    big_cl = tg.frames["big_img"].prepare(buf_wide, T_extra.flatten())
    img_np = tg.frames["img"].buffer_from_cl(img_cl).reshape(tg.vision_input_shapes["img"]).astype(np.uint8, copy=False)
    big_np = tg.frames["big_img"].buffer_from_cl(big_cl).reshape(tg.vision_input_shapes["big_img"]).astype(np.uint8, copy=False)

    # Vision cosine: tinygrad vision vs RKNN vision on same prepared uint8 tensors.
    tg_v = tg.vision_run(
      img=Tensor(np.ascontiguousarray(img_np), dtype=dtypes.uint8).realize(),
      big_img=Tensor(np.ascontiguousarray(big_np), dtype=dtypes.uint8).realize(),
    ).contiguous().realize().uop.base.buffer.numpy().astype(np.float32)
    rk_v = np.asarray(rknn.run_vision(img_np, big_np), dtype=np.float32).reshape(-1)
    vision_cos = cosine_sim(tg_v, rk_v)
    vision_rows.append({"frame": i, "cosine": vision_cos})

    # Policy isolation: feed tinygrad hidden-state-derived queue into both policies.
    desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
    desire[0] = 0.0
    new_desire = np.where(desire - prev_desire > 0.99, desire, 0.0).astype(np.float32)
    prev_desire[:] = desire

    tg_hidden = tg_v[hs_slice][np.newaxis, :].astype(np.float32)
    q.enqueue({"features_buffer": tg_hidden, "desire_pulse": new_desire})
    np_inputs["desire_pulse"][:] = q.get("desire_pulse")["desire_pulse"]
    np_inputs["features_buffer"][:] = q.get("features_buffer")["features_buffer"]
    np_inputs["traffic_convention"][:] = traffic

    tg_p = tg.policy_run(
      desire_pulse=Tensor(np.ascontiguousarray(np_inputs["desire_pulse"]), device="CL").realize(),
      traffic_convention=Tensor(np.ascontiguousarray(np_inputs["traffic_convention"]), device="CL").realize(),
      features_buffer=Tensor(np.ascontiguousarray(np_inputs["features_buffer"]), device="CL").realize(),
    ).contiguous().realize().uop.base.buffer.numpy().astype(np.float32)
    rk_p = np.asarray(
      rknn.run_policy(np_inputs["desire_pulse"], np_inputs["traffic_convention"], np_inputs["features_buffer"]),
      dtype=np.float32,
    ).reshape(-1)
    policy_cos = cosine_sim(tg_p, rk_p)
    policy_rows.append({"frame": i, "cosine": policy_cos})

    if i % 100 == 0:
      print(f"processed {i}/{n}")

  vision_cos = [r["cosine"] for r in vision_rows]
  policy_cos = [r["cosine"] for r in policy_rows]
  worst_vision = sorted(vision_rows, key=lambda x: x["cosine"])[:20]
  worst_policy = sorted(policy_rows, key=lambda x: x["cosine"])[:20]

  summary = {
    "segment": seg.name,
    "frames_processed": len(vision_rows),
    "vision_cosine_summary": summarize(vision_cos),
    "policy_cosine_summary_tinygrad_features": summarize(policy_cos),
    "worst_vision_frames": worst_vision,
    "worst_policy_frames_tinygrad_features": worst_policy,
  }

  (out_dir / "vision_cosine_per_frame.json").write_text(json.dumps(vision_rows))
  (out_dir / "policy_cosine_per_frame_tg_features.json").write_text(json.dumps(policy_rows))
  (out_dir / "cosine_summary.json").write_text(json.dumps(summary, indent=2))
  print(json.dumps(summary, indent=2))
  print(f"wrote {(out_dir / 'cosine_summary.json')}")


if __name__ == "__main__":
  main()
