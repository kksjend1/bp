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

from openpilot.tools.lib.logreader import LogReader
from openpilot.tools.lib.framereader import FrameReader
from openpilot.selfdrive.test.process_replay.process_replay import get_process_config, replay_process


REALDATA_ROOT = Path("/data/media/0/realdata")
OUT_ROOT_DEFAULT = Path("/data/openpilot/selfdrive/modeld/testdata/blip_audit")

class MappedFrameReader:
  def __init__(self, fr: FrameReader, frame_id_to_index: dict[int, int]):
    self._fr = fr
    self._map = frame_id_to_index
    self.w, self.h, self.frame_count, self.pix_fmt = fr.w, fr.h, fr.frame_count, fr.pix_fmt

  def get(self, frame_id: int):
    idx = self._map.get(int(frame_id), None)
    # Some logs can contain cameraState frameIds with no encodeIdx mapping (e.g. pre-roll).
    # Fall back to treating frameId as the direct index for robustness.
    return self._fr.get(int(frame_id) if idx is None else idx)


@dataclass(frozen=True)
class Thresholds:
  y20_jump_m: float = 0.7
  hs_norm_drop_ratio: float = 0.25
  lead_absmax: float = 120.0


def _is_segment_dir(p: Path) -> bool:
  if not p.is_dir():
    return False
  # segment dirs look like YYYY-MM-DD--HH-MM-SS--N
  return p.name.count("--") >= 2 and not p.name.endswith("--boot")


def list_segments(root: Path) -> list[Path]:
  segs = [p for p in root.iterdir() if _is_segment_dir(p)]
  # stable order: route timestamp then segment index
  def k(p: Path) -> tuple[str, int]:
    parts = p.name.split("--")
    seg_i = int(parts[-1]) if parts[-1].isdigit() else 0
    return ("--".join(parts[:-1]), seg_i)
  return sorted(segs, key=k)


def load_metadata(model_dir: Path) -> dict[str, Any]:
  import pickle
  v_path = model_dir / "driving_vision_metadata.pkl"
  p_path = model_dir / "driving_policy_metadata.pkl"
  with open(v_path, "rb") as f:
    v = pickle.load(f)
  with open(p_path, "rb") as f:
    p = pickle.load(f)
  v_out_shape = v["output_shapes"]["outputs"]
  p_out_shape = p["output_shapes"]["outputs"]
  return {
    "vision_output_slices": v["output_slices"],
    "policy_output_slices": p["output_slices"],
    "vision_output_size": int(np.prod(v_out_shape)),
    "policy_output_size": int(np.prod(p_out_shape)),
  }


def y_at_20m_from_modelv2(modelv2) -> float | None:
  try:
    xs = np.asarray(modelv2.position.x, dtype=np.float64)
    ys = np.asarray(modelv2.position.y, dtype=np.float64)
  except Exception:
    return None
  if xs.size < 3 or ys.size != xs.size:
    return None
  if not np.all(np.diff(xs) >= 0):
    return None
  if 20.0 < xs[0] or 20.0 > xs[-1]:
    return None
  return float(np.interp(20.0, xs, ys))


def lead_absmax_from_modelv2(modelv2) -> float | None:
  try:
    leads = modelv2.leadsV3
    if len(leads) == 0:
      return None
    l0 = leads[0]
    vals = []
    for name in ("x", "y", "v", "a"):
      if hasattr(l0, name):
        arr = getattr(l0, name)
        if len(arr):
          vals.append(float(np.max(np.abs(np.asarray(arr, dtype=np.float64)))))
    return max(vals) if vals else None
  except Exception:
    return None


def hidden_state_norm_from_rawpred(rawpred_bytes: bytes, meta: dict[str, Any]) -> float | None:
  if not rawpred_bytes:
    return None
  vision_size = meta["vision_output_size"]
  # raw_pred is concat(vision_flat, policy_flat) as float32
  arr = np.frombuffer(rawpred_bytes, dtype=np.float32)
  if arr.size < vision_size:
    return None
  vision = arr[:vision_size]
  hs_slice = meta["vision_output_slices"].get("hidden_state", None)
  if hs_slice is None:
    return None
  hs = vision[hs_slice]
  return float(np.linalg.norm(hs.astype(np.float64), ord=2))


def compute_metrics(modelv2_msgs: list[Any], meta: dict[str, Any], thresholds: Thresholds) -> dict[str, Any]:
  y20 = []
  hs_norm = []
  lead_abs = []
  frame_ids = []

  for m in modelv2_msgs:
    mv = m.modelV2
    frame_ids.append(int(getattr(mv, "frameId", -1)))
    y20.append(y_at_20m_from_modelv2(mv))
    lead_abs.append(lead_absmax_from_modelv2(mv))
    hs_norm.append(hidden_state_norm_from_rawpred(getattr(mv, "rawPredictions", b""), meta))

  def diffs(x: list[float | None]) -> list[float | None]:
    out: list[float | None] = [None]
    for i in range(1, len(x)):
      if x[i] is None or x[i-1] is None:
        out.append(None)
      else:
        out.append(float(x[i] - x[i-1]))
    return out

  dy20 = diffs(y20)
  dhs = diffs(hs_norm)

  y20_blips = [i for i, d in enumerate(dy20) if d is not None and abs(d) >= thresholds.y20_jump_m]
  lead_blips = [i for i, v in enumerate(lead_abs) if v is not None and v >= thresholds.lead_absmax]

  hs_blips = []
  for i in range(1, len(hs_norm)):
    a = hs_norm[i-1]
    b = hs_norm[i]
    if a is None or b is None:
      continue
    if a > 1e-6 and (b / a) <= thresholds.hs_norm_drop_ratio:
      hs_blips.append(i)

  def topk_abs(d: list[float | None], k: int = 10) -> list[tuple[int, float]]:
    pairs = [(i, float(abs(v))) for i, v in enumerate(d) if v is not None]
    pairs.sort(key=lambda t: t[1], reverse=True)
    return pairs[:k]

  return {
    "n": len(modelv2_msgs),
    "frame_ids": frame_ids,
    "y20": y20,
    "dy20": dy20,
    "hs_norm": hs_norm,
    "dhs_norm": dhs,
    "lead_absmax": lead_abs,
    "blips": {
      "y20_jump_idx": y20_blips,
      "hs_collapse_idx": hs_blips,
      "lead_saturate_idx": lead_blips,
    },
    "top": {
      "dy20_abs": topk_abs(dy20),
      "dhs_abs": topk_abs(dhs),
      "lead_abs": sorted([(i, float(v)) for i, v in enumerate(lead_abs) if v is not None], key=lambda t: t[1], reverse=True)[:10],
    },
  }


def run_modeld_replay(rlog_path: Path, fcamera_path: Path, ecamera_path: Path | None, use_rknn: bool) -> list[Any]:
  all_msgs = [m for m in LogReader(str(rlog_path)) if m.which() not in ("driverCameraState", "driverEncodeIdx")]

  # Build frameId -> encodeId mapping so process_replay can request frames by cameraState.frameId.
  frame_maps: dict[str, dict[int, int]] = {"roadCameraState": {}, "wideRoadCameraState": {}}
  for m in all_msgs:
    w = m.which()
    if w == "roadEncodeIdx":
      s = m.roadEncodeIdx
      frame_maps["roadCameraState"][int(s.frameId)] = int(s.encodeId)
    elif w == "wideRoadEncodeIdx":
      s = m.wideRoadEncodeIdx
      frame_maps["wideRoadCameraState"][int(s.frameId)] = int(s.encodeId)

  min_road = min(frame_maps["roadCameraState"].keys(), default=None)
  min_wide = min(frame_maps["wideRoadCameraState"].keys(), default=None)

  # Keep cameraState messages even if encodeIdx is missing for early frames.
  # We'll fall back to using frameId as the video frame index in that case.
  lr = list(all_msgs)

  # Ensure modeld sees initial messages immediately (some segments start with camera states).
  if lr:
    t0 = int(lr[0].logMonoTime)
    for typ in ("deviceState", "liveCalibration", "liveDelay", "carState", "carControl", "driverMonitoringState"):
      init_msg = next((m for m in all_msgs if m.which() == typ), None)
      if init_msg is not None:
        b = init_msg.as_builder()
        b.logMonoTime = t0
        lr.insert(0, b.as_reader())

  frs: dict[str, FrameReader] = {}
  # modeld wants NV12 frames via VisionIPC
  road_fr = FrameReader(str(fcamera_path), pix_fmt="nv12", loglevel="quiet")
  frs["roadCameraState"] = MappedFrameReader(road_fr, frame_maps["roadCameraState"]) if frame_maps["roadCameraState"] else road_fr
  if ecamera_path is not None and ecamera_path.exists():
    wide_fr = FrameReader(str(ecamera_path), pix_fmt="nv12", loglevel="quiet")
    frs["wideRoadCameraState"] = MappedFrameReader(wide_fr, frame_maps["wideRoadCameraState"]) if frame_maps["wideRoadCameraState"] else wide_fr

  env_prev = dict(os.environ)
  try:
    os.environ["USE_RKNN"] = "1" if use_rknn else "0"
    # Needed for hidden-state / raw output metrics
    os.environ["SEND_RAW_PRED"] = "1"
    # Keep RKNN blip guard enabled by default (user requested)
    cfg = get_process_config("modeld")
    cfg.timeout = int(os.getenv("BLIP_AUDIT_MODELD_TIMEOUT_S", "180"))
    captured = {}
    try:
      msgs = replay_process(cfg, lr, frs=frs, disable_progress=True, captured_output_store=captured)
    except Exception:
      out = captured.get("modeld", {}).get("out", "")
      err = captured.get("modeld", {}).get("err", "")
      print("\n--- modeld stdout tail ---")
      print("\n".join(out.splitlines()[-80:]))
      print("\n--- modeld stderr tail ---")
      print("\n".join(err.splitlines()[-120:]))
      raise
  finally:
    os.environ.clear()
    os.environ.update(env_prev)

  return [m for m in msgs if m.which() == "modelV2"]


def main() -> None:
  parser = argparse.ArgumentParser(description="Run tinygrad vs RKNN modeld replay over /data/media/0/realdata and detect blips.")
  parser.add_argument("--root", type=Path, default=REALDATA_ROOT)
  parser.add_argument("--out", type=Path, default=OUT_ROOT_DEFAULT)
  parser.add_argument("--model-dir", type=Path, default=Path("/data/openpilot/selfdrive/modeld/models"))
  parser.add_argument("--backend", choices=("tinygrad", "rknn", "both"), default="both",
                      help="Which backend(s) to run. 'both' runs tinygrad then rknn sequentially.")
  parser.add_argument("--max-segments", type=int, default=0, help="0 = all segments")
  parser.add_argument("--y20-jump-m", type=float, default=Thresholds.y20_jump_m)
  parser.add_argument("--hs-drop-ratio", type=float, default=Thresholds.hs_norm_drop_ratio)
  parser.add_argument("--lead-absmax", type=float, default=Thresholds.lead_absmax)
  args = parser.parse_args()

  thresholds = Thresholds(args.y20_jump_m, args.hs_drop_ratio, args.lead_absmax)
  meta = load_metadata(args.model_dir)

  segs = list_segments(args.root)
  if args.max_segments and args.max_segments > 0:
    segs = segs[: args.max_segments]

  args.out.mkdir(parents=True, exist_ok=True)
  per_segment_path = args.out / "per_segment.jsonl"
  summary_path = args.out / "summary.json"

  summary: dict[str, Any] = {
    "root": str(args.root),
    "segments_total": len(segs),
    "thresholds": thresholds.__dict__,
    "segments": [],
    "aggregate": {},
  }

  agg = {
    "tinygrad": {"y20": 0, "hs": 0, "lead": 0, "n": 0},
    "rknn": {"y20": 0, "hs": 0, "lead": 0, "n": 0},
    "rknn_only": {"y20": 0, "hs": 0, "lead": 0},
  }

  with per_segment_path.open("w") as f_out:
    for si, seg in enumerate(segs, 1):
      rlog = seg / "rlog.zst"
      fcamera = seg / "fcamera.hevc"
      ecamera = seg / "ecamera.hevc"
      if not (rlog.exists() and fcamera.exists()):
        continue

      t0 = time.monotonic()
      tiny = None
      rknn = None
      if args.backend in ("tinygrad", "both"):
        tiny_msgs = run_modeld_replay(rlog, fcamera, ecamera if ecamera.exists() else None, use_rknn=False)
        tiny = compute_metrics(tiny_msgs, meta, thresholds)
      if args.backend in ("rknn", "both"):
        rknn_msgs = run_modeld_replay(rlog, fcamera, ecamera if ecamera.exists() else None, use_rknn=True)
        rknn = compute_metrics(rknn_msgs, meta, thresholds)
      dt = time.monotonic() - t0

      def bcount(m: dict[str, Any]) -> dict[str, int]:
        b = m["blips"]
        return {"y20": len(b["y20_jump_idx"]), "hs": len(b["hs_collapse_idx"]), "lead": len(b["lead_saturate_idx"]), "n": int(m["n"])}

      ct = bcount(tiny) if tiny is not None else {"y20": 0, "hs": 0, "lead": 0, "n": 0}
      cr = bcount(rknn) if rknn is not None else {"y20": 0, "hs": 0, "lead": 0, "n": 0}

      # RKNN-only indices
      tiny_sets = {
        "y20": set(tiny["blips"]["y20_jump_idx"]) if tiny is not None else set(),
        "hs": set(tiny["blips"]["hs_collapse_idx"]) if tiny is not None else set(),
        "lead": set(tiny["blips"]["lead_saturate_idx"]) if tiny is not None else set(),
      }
      rknn_sets = {
        "y20": set(rknn["blips"]["y20_jump_idx"]) if rknn is not None else set(),
        "hs": set(rknn["blips"]["hs_collapse_idx"]) if rknn is not None else set(),
        "lead": set(rknn["blips"]["lead_saturate_idx"]) if rknn is not None else set(),
      }
      only = {k: sorted(list(rknn_sets[k] - tiny_sets[k])) for k in rknn_sets}

      rec = {
        "segment": seg.name,
        "elapsed_s": dt,
        "counts": {"tinygrad": ct, "rknn": cr, "rknn_only": {k: len(v) for k, v in only.items()}},
        "rknn_only_examples": {k: v[:20] for k, v in only.items()},
        "top": {"tinygrad": (tiny["top"] if tiny is not None else {}), "rknn": (rknn["top"] if rknn is not None else {})},
      }
      f_out.write(json.dumps(rec) + "\n")
      summary["segments"].append(rec)

      for k in ("y20", "hs", "lead"):
        agg["tinygrad"][k] += ct[k]
        agg["rknn"][k] += cr[k]
        agg["rknn_only"][k] += len(only[k])
      agg["tinygrad"]["n"] += ct["n"]
      agg["rknn"]["n"] += cr["n"]

      print(f"[{si}/{len(segs)}] {seg.name} tiny(y20={ct['y20']} hs={ct['hs']} lead={ct['lead']}) "
            f"rknn(y20={cr['y20']} hs={cr['hs']} lead={cr['lead']}) only(y20={len(only['y20'])} hs={len(only['hs'])} lead={len(only['lead'])}) "
            f"{dt:.1f}s")

  summary["aggregate"] = agg
  summary_path.write_text(json.dumps(summary, indent=2))
  print(f"\nWrote {per_segment_path}")
  print(f"Wrote {summary_path}")


if __name__ == "__main__":
  main()

