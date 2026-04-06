#!/usr/bin/env python3
import time
import threading

from cereal import log
from openpilot.system.hardware.ka2.hardware import Ka2

# Rate limit D-Bus / NM queries (same rationale as prior mmcli throttling)
QUERY_INTERVAL = 2.0

NetworkType = log.DeviceState.NetworkType
NETWORK_TYPES = {
  NetworkType.none:   "Offline",
  NetworkType.wifi:   "Wi-Fi",
  NetworkType.cell2G: "2G",
  NetworkType.cell3G: "3G",
  NetworkType.cell4G: "4G LTE",
}

_ka2 = Ka2()
_ka2_last_update = 0.0
_ka2_cached_type = NetworkType.none
_ka2_lock = threading.Lock()

_cellular_bundle: dict | None = None
_cellular_bundle_time = 0.0
_cellular_lock = threading.Lock()


def _default_cellular_bundle() -> dict:
  return {
    "sim_present": False,
    "data_session_up": False,
    "modem_state": "unknown",
    "technology": None,
    "operator": None,
    "wwan_tx_bytes": -1,
    "wwan_rx_bytes": -1,
    "summary": "Unknown",
  }


def _refresh_cellular_bundle() -> None:
  global _cellular_bundle, _cellular_bundle_time
  with _cellular_lock:
    now = time.monotonic()
    if _cellular_bundle is not None and now - _cellular_bundle_time < QUERY_INTERVAL:
      return
    try:
      _cellular_bundle = _ka2.get_cellular_display_status()
    except Exception:
      _cellular_bundle = _default_cellular_bundle()
    _cellular_bundle_time = now


def get_network_type():
  global _ka2_last_update, _ka2_cached_type
  with _ka2_lock:
    if (now := time.monotonic()) - _ka2_last_update >= QUERY_INTERVAL:
      try:
        _ka2_cached_type = _ka2.get_network_type()
      except Exception:
        _ka2_cached_type = NetworkType.none
      _ka2_last_update = now
    return NETWORK_TYPES.get(_ka2_cached_type, "Unknown")


def get_sim_status() -> str:
  """Human summary for legacy app field `simStatus`."""
  _refresh_cellular_bundle()
  with _cellular_lock:
    return (_cellular_bundle or _default_cellular_bundle()).get("summary", "Unknown")


def get_sim_status_detail() -> dict:
  """Structured cellular/SIM state for `simStatusDetail` (msgpack-friendly)."""
  _refresh_cellular_bundle()
  with _cellular_lock:
    return dict(_cellular_bundle or _default_cellular_bundle())
