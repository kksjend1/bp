#!/usr/bin/env python3
import time
import threading

from cereal import log
from openpilot.system.hardware.ka2.hardware import Ka2

QUERY_INTERVAL = 2.0

NetworkType = log.DeviceState.NetworkType
NETWORK_TYPES = {
  NetworkType.none:   "Offline",
  NetworkType.wifi:   "Wi-Fi",
  NetworkType.cell2G: "2G",
  NetworkType.cell3G: "3G",
  NetworkType.cell4G: "4G",
}

_ka2 = Ka2()

_lock = threading.Lock()
_cached_network_type = NetworkType.none
_cached_cellular_bundle: dict | None = None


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


def _refresh_loop() -> None:
  global _cached_network_type, _cached_cellular_bundle
  while True:
    try:
      nt = _ka2.get_network_type()
    except Exception:
      nt = NetworkType.none
    try:
      cb = _ka2.get_cellular_display_status()
    except Exception:
      cb = _default_cellular_bundle()

    with _lock:
      _cached_network_type = nt
      _cached_cellular_bundle = cb

    time.sleep(QUERY_INTERVAL)


threading.Thread(target=_refresh_loop, daemon=True).start()


def get_network_type():
  with _lock:
    return NETWORK_TYPES.get(_cached_network_type, "Unknown")


def get_sim_status() -> str:
  with _lock:
    return (_cached_cellular_bundle or _default_cellular_bundle()).get("summary", "Unknown")


def get_sim_status_detail() -> dict:
  with _lock:
    return dict(_cached_cellular_bundle or _default_cellular_bundle())
