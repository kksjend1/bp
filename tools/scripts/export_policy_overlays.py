#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageTransform
from av import VideoFrame

from msgq.visionipc import VisionIpcServer, VisionIpcClient, VisionStreamType
from openpilot.common.transformations.camera import DEVICE_CAMERAS, get_view_frame_from_calib_frame
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan
from openpilot.selfdrive.modeld.modeld import ModelState, ModelStateRKNN
from openpilot.selfdrive.modeld.models.commonmodel_pyx import CLContext
from openpilot.tools.lib.framereader import FrameReader
from openpilot.tools.lib.logreader import LogReader
from tinygrad.runtime.ops_cl import set_external_cl_context

KA2_MODEL_X_OFFSET_PIX = -10.0


class Calibration:
  def __init__(self, rpy: np.ndarray, intrinsic: np.ndarray, calib_scale: float):
    self.intrinsic = intrinsic
    self.extrinsics_matrix = get_view_frame_from_calib_frame(rpy[0], rpy[1], rpy[2], 0.0)[:, :3]
    self.zoom = calib_scale

  def car_space_to_bb(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    car_space_projective = np.column_stack((x, y, z)).T
    ep = self.extrinsics_matrix.dot(car_space_projective)
    kep = self.intrinsic.dot(ep)
    denom = kep[-1, :]
    valid = np.abs(denom) > 1e-6
    pts = np.full((kep.shape[1], 2), np.nan, dtype=np.float64)
    if np.any(valid):
      pts[valid] = (kep[:-1, valid] / denom[valid]).T
    return pts / self.zoom


def decode_nv12_to_rgb(data: np.ndarray, width: int, height: int) -> np.ndarray:
  if data.ndim == 1:
    rows = height * 3 // 2
    stride = data.size // rows
    imgff = data.reshape((rows, stride))
    nv12 = np.ascontiguousarray(imgff[:, :width])
  else:
    nv12 = np.ascontiguousarray(data[: height * 3 // 2, : width])
  frame = VideoFrame.from_ndarray(nv12, format="nv12")
  return frame.reformat(width=width, height=height, format="rgb24").to_ndarray()


def warp_to_replay_view(rgb: np.ndarray, bb_scale: float, out_size: tuple[int, int] = (640, 480)) -> np.ndarray:
  out_w, out_h = out_size
  pil = Image.fromarray(rgb)
  transform = ImageTransform.AffineTransform((bb_scale, 0.0, 0.0, 0.0, bb_scale, 0.0))
  warped = pil.transform((out_w, out_h), transform, resample=Image.Resampling.BILINEAR)
  return np.asarray(warped)


def draw_projected_polyline(draw: ImageDraw.ImageDraw, pts: np.ndarray, width: int, height: int, color: tuple[int, int, int]) -> None:
  valid_seq: list[tuple[int, int]] = []
  for p in pts:
    if not np.isfinite(p[0]) or not np.isfinite(p[1]):
      if len(valid_seq) >= 2:
        draw.line(valid_seq, fill=color, width=2)
      valid_seq = []
      continue
    x, y = int(round(p[0])), int(round(p[1]))
    if 0 <= x < width and 0 <= y < height:
      valid_seq.append((x, y))
    else:
      if len(valid_seq) >= 2:
        draw.line(valid_seq, fill=color, width=2)
      valid_seq = []
  if len(valid_seq) >= 2:
    draw.line(valid_seq, fill=color, width=2)


def overlay_model(img: np.ndarray, out: dict[str, np.ndarray], calibration: Calibration | None) -> np.ndarray:
  if calibration is None:
    return img

  h, w = img.shape[:2]
  pil = Image.fromarray(img)
  draw = ImageDraw.Draw(pil)

  lead = np.asarray(out["lead"])[0]
  lead_prob = np.asarray(out["lead_prob"])[0]
  for i in range(3):
    if float(lead_prob[i]) < 0.5:
      continue
    x = float(lead[i, 0, 0]) - RADAR_TO_CAMERA
    y = float(lead[i, 0, 1])
    px = int(round(-y * 6 + (w // 2)))
    py = int(round(h - x * 4))
    if 0 <= px < w and 0 <= py < h:
      draw.ellipse((px - 5, py - 5, px + 5, py + 5), outline=(255, 255, 0), width=2)

  xidx = np.asarray(ModelConstants.X_IDXS, dtype=np.float64)
  lane_lines = np.asarray(out["lane_lines"])[0]
  lane_lines_prob = np.asarray(out["lane_lines_prob"])[0, 1::2]
  for i in range(4):
    y = lane_lines[i, :, 0].astype(np.float64)
    z = lane_lines[i, :, 1].astype(np.float64)
    pts = calibration.car_space_to_bb(xidx, y, z)
    draw_projected_polyline(draw, pts, w, h, (0, int(255 * float(lane_lines_prob[i])), 0))

  road_edges = np.asarray(out["road_edges"])[0]
  road_edge_std = np.asarray(out["road_edges_stds"])[0, :, 0, 0]
  for i in range(2):
    y = road_edges[i, :, 0].astype(np.float64)
    z = road_edges[i, :, 1].astype(np.float64)
    pts = calibration.car_space_to_bb(xidx, y, z)
    prob = max(1.0 - float(road_edge_std[i]), 0.0)
    draw_projected_polyline(draw, pts, w, h, (int(255 * prob), 0, 0))

  pos = np.asarray(out["plan"])[0, :, Plan.POSITION]
  x = pos[:, 0].astype(np.float64)
  y = pos[:, 1].astype(np.float64)
  z = pos[:, 2].astype(np.float64) + 1.22
  pts = calibration.car_space_to_bb(x, y, z)
  draw_projected_polyline(draw, pts, w, h, (255, 0, 0))

  return np.asarray(pil)


def load_segment_meta(segment_dir: Path) -> tuple[str, str, np.ndarray]:
  log_candidates = [segment_dir / "qlog.zst", segment_dir / "rlog.zst", segment_dir / "qlog", segment_dir / "rlog"]
  device_type = "tici"
  sensor = "ox03c10"
  rpy = np.zeros(3, dtype=np.float32)
  for p in log_candidates:
    if not p.exists():
      continue
    for m in LogReader(str(p)):
      which = m.which()
      if which == "deviceState":
        device_type = str(m.deviceState.deviceType)
      elif which == "roadCameraState":
        sensor = str(m.roadCameraState.sensor)
      elif which == "liveCalibration":
        vals = list(m.liveCalibration.rpyCalib)
        if len(vals) >= 3:
          rpy = np.asarray(vals[:3], dtype=np.float32)
          return device_type, sensor, rpy
    return device_type, sensor, rpy
  return device_type, sensor, rpy


def run_export(segment_dir: Path, backend: str, out_dir: Path) -> int:
  fr_road = FrameReader(str(segment_dir / "fcamera.hevc"), pix_fmt="nv12", loglevel="quiet", cache_size=2)
  fr_wide = FrameReader(str(segment_dir / "ecamera.hevc"), pix_fmt="nv12", loglevel="quiet", cache_size=2)
  n = min(fr_road.frame_count, fr_wide.frame_count)

  device_type, sensor, rpy = load_segment_meta(segment_dir)
  camera = DEVICE_CAMERAS.get((device_type, sensor), DEVICE_CAMERAS[("tici", "ox03c10")])
  calib_scale = camera.fcam.width / 640.0
  calibration = Calibration(rpy, camera.fcam.intrinsics, calib_scale)
  bb_scale = camera.fcam.width / 640.0
  model_transform_main = get_warp_matrix(rpy, camera.fcam.intrinsics, False, x_offset_pix=KA2_MODEL_X_OFFSET_PIX).astype(np.float32)
  model_transform_extra = get_warp_matrix(rpy, camera.ecam.intrinsics, True, x_offset_pix=KA2_MODEL_X_OFFSET_PIX).astype(np.float32)

  cl = CLContext()
  if backend == "tinygrad":
    set_external_cl_context(cl.context_ptr, cl.device_id_ptr, cl.queue_ptr)
    os.environ.pop("USE_RKNN", None)
    model = ModelState(cl)
  else:
    os.environ["USE_RKNN"] = "1"
    model = ModelStateRKNN(cl)

  server = VisionIpcServer("camerad")
  size = fr_road.w * fr_road.h * 3 // 2
  server.create_buffers_with_sizes(VisionStreamType.VISION_STREAM_ROAD, 2, fr_road.w, fr_road.h, size, fr_road.w, fr_road.w * fr_road.h)
  server.create_buffers_with_sizes(VisionStreamType.VISION_STREAM_WIDE_ROAD, 2, fr_wide.w, fr_wide.h, size, fr_wide.w, fr_wide.w * fr_wide.h)
  server.start_listener()
  c0 = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_ROAD, True, cl)
  c1 = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, True, cl)
  while not c0.connect(False):
    time.sleep(0.01)
  while not c1.connect(False):
    time.sleep(0.01)

  traffic = np.array([1.0, 0.0], dtype=np.float32)
  out_dir.mkdir(parents=True, exist_ok=True)
  written = 0
  for i in range(n):
    road = fr_road.get(i)
    wide = fr_wide.get(i)
    ts = int(i * 50_000_000)
    server.send(VisionStreamType.VISION_STREAM_ROAD, road, i, ts, ts)
    server.send(VisionStreamType.VISION_STREAM_WIDE_ROAD, wide, i, ts, ts)
    vb0 = c0.recv(timeout_ms=100)
    vb1 = c1.recv(timeout_ms=100)
    if vb0 is None or vb1 is None:
      continue

    out = model.run(
      {name: vb1 if "big" in name else vb0 for name in model.vision_input_names},
      {name: model_transform_extra if "big" in name else model_transform_main for name in model.vision_input_names},
      {"desire_pulse": np.zeros(model.prev_desire.shape, np.float32), "traffic_convention": traffic},
      False,
      i,
    )

    rgb = decode_nv12_to_rgb(road, fr_road.w, fr_road.h)
    warped = warp_to_replay_view(rgb, bb_scale, (640, 480))
    over = overlay_model(warped, out, calibration)
    Image.fromarray(over).save(out_dir / f"frame_{i:05d}.png")
    written += 1
    if i % 100 == 0:
      print(f"[{backend}] frame {i}/{n}")

  return written


def main() -> None:
  p = argparse.ArgumentParser(description="Export per-frame policy overlays for tinygrad and RKNN")
  p.add_argument("--segment", default="/data/media/0/realdata/2026-03-31--07-40-39--0")
  args = p.parse_args()

  os.environ["SEND_RAW_PRED"] = "1"
  segment_dir = Path(args.segment)
  tg_out = segment_dir / "overlay_tinygrad"
  rk_out = segment_dir / "overlay_rknn"

  n_tg = run_export(segment_dir, "tinygrad", tg_out)
  n_rk = run_export(segment_dir, "rknn", rk_out)
  print(f"tinygrad overlays: {n_tg} -> {tg_out}")
  print(f"rknn overlays: {n_rk} -> {rk_out}")


if __name__ == "__main__":
  main()
