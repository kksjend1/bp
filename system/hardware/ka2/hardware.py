import hashlib
import json
import os
import subprocess
import threading
from pathlib import Path

from cereal import log
from openpilot.common.gpio import get_irqs_for_action
from openpilot.system.hardware.base import HardwareBase, ThermalConfig, ThermalZone
from openpilot.system.hardware.ka2 import iwlist

# Use nmcli/mmcli subprocesses instead of python-dbus to avoid
# "malloc unaligned fastbin chunk detected" thread-unsafe C-library D-Bus errors.

NetworkType = log.DeviceState.NetworkType
NetworkStrength = log.DeviceState.NetworkStrength


def sudo_write(val, path) -> None:
  data = str(val)
  try:
    with open(path, "w") as f:
      f.write(data)
  except PermissionError:
    if subprocess.run(["sudo", "chmod", "a+w", path], check=False).returncode == 0:
      try:
        with open(path, "w") as f:
          f.write(data)
      except PermissionError:
        subprocess.run(["sudo", "sh", "-c", f"echo {data} > {path}"], check=False)
  except Exception:
    pass


def sudo_read(path: str) -> str:
  try:
    return subprocess.run(["sudo", "cat", path], check=True, capture_output=True, text=True).stdout.strip()
  except Exception:
    return ""


def affine_irq(val, action) -> None:
  if not (irqs := get_irqs_for_action(action)):
    print(f"No IRQs found for '{action}'")
    return
  for i in irqs:
    sudo_write(str(val), f"/proc/irq/{i}/smp_affinity_list")


class Ka2(HardwareBase):
  _MODEM_CACHE_TTL = 1.0

  def __init__(self):
    super().__init__()
    self._lock = threading.RLock()
    self._modem_cache: dict = {}
    self._modem_cache_ts: float = 0

  def _run_nmcli(self, args, timeout=5) -> str:
    try:
      return subprocess.run(["nmcli"] + args, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:
      return ""

  def _run_mmcli_json(self, args, timeout=5) -> dict:
    try:
      return json.loads(subprocess.run(["mmcli", "-J"] + args, capture_output=True, text=True, timeout=timeout).stdout)
    except Exception:
      return {}

  def _modem_json(self) -> dict:
    """Cached mmcli -J -m 0 result (1s TTL) to avoid repeated subprocess spawns."""
    import time
    now = time.monotonic()
    if now - self._modem_cache_ts < self._MODEM_CACHE_TTL and self._modem_cache:
      return self._modem_cache
    self._modem_cache = self._run_mmcli_json(["-m", "0"])
    self._modem_cache_ts = now
    return self._modem_cache

  def _modem_generic(self) -> dict:
    return self._modem_json().get("modem", {}).get("generic", {})

  def _modem_3gpp(self) -> dict:
    return self._modem_json().get("modem", {}).get("3gpp", {}) or {}

  def _wwan0_has_ipv4(self) -> bool:
    """True if wwan0 has a non-loopback IPv4 (data path up even if MM state lags)."""
    if not Path("/sys/class/net/wwan0").exists():
      return False
    try:
      out = subprocess.run(
        ["ip", "-4", "-o", "addr", "show", "dev", "wwan0"],
        capture_output=True, text=True, timeout=2,
      ).stdout
    except Exception:
      return False
    if " inet " not in out:
      return False
    addr = out.split(" inet ", 1)[1].split()[0].split("/")[0]
    return bool(addr) and not addr.startswith("127.")

  def _modem_network_type(self):
    """Return cellular NetworkType from ModemManager state, or None."""
    mg = self._modem_generic()
    if mg.get("state", "").lower() != "connected":
      return None
    at = mg.get("access-technologies", [])
    techs = " ".join(at).lower() if isinstance(at, list) else str(at).lower()
    if "lte" in techs:
      return NetworkType.cell4G
    if any(x in techs for x in ("umts", "hspa")):
      return NetworkType.cell3G
    return NetworkType.cell2G

  # -- trivial overrides --

  def get_os_version(self):
    with open("/VERSION") as f:
      return f.read().strip()

  def get_device_type(self):
    return "ka2"

  def reboot(self, reason=None):
    subprocess.run(["sudo", "reboot"], check=False)

  def uninstall(self):
    Path("/data/__system_reset__").touch()
    os.sync()
    self.reboot()

  def get_current_power_draw(self):
    return HardwareBase.read_param_file("/sys/bus/i2c/devices/0-0040/hwmon/hwmon1/power1_input", int, 0) / 1e6

  def get_serial(self):
    try:
      if out := subprocess.run(["grep", "Serial", "/proc/cpuinfo"], capture_output=True, text=True).stdout:
        return out.split(':')[-1].strip()
    except Exception:
      pass
    return ""

  # -- network --

  def get_network_type(self):
    with self._lock:
      out = self._run_nmcli(["-t", "-f", "TYPE,STATE,NAME", "connection", "show", "--active"])
      if out:
        has_ethernet = False
        has_wifi = False
        has_gsm = False
        for line in out.splitlines():
          parts = line.split(':')
          conn_type = parts[0]
          conn_name = parts[2] if len(parts) > 2 else ""
          if "ethernet" in conn_type:
            has_ethernet = True
          elif "wireless" in conn_type and conn_name != "Hotspot":
            has_wifi = True
          elif conn_type == "gsm":
            has_gsm = True

        if has_ethernet:
          return NetworkType.ethernet
        if has_wifi:
          return NetworkType.wifi
        if has_gsm:
          if nt := self._modem_network_type():
            return nt

      # NM has no usable active connection -- check ModemManager directly
      # (wwan0 brought up via MM + ip, not managed by NM)
      if nt := self._modem_network_type():
        return nt
      return NetworkType.none

  def get_sim_info(self):
    with self._lock:
      modem_generic = self._modem_generic()
      if not (sim_path := modem_generic.get("sim")) or sim_path == "/":
        return {
          'sim_id': '',
          'mcc_mnc': None,
          'network_type': ["Unknown"],
          'sim_state': ["ABSENT"],
          'data_connected': False
        }

      sim_props = self._run_mmcli_json(["-i", sim_path.split('/')[-1]]).get("sim", {}).get("properties", {})
      state_ok = modem_generic.get("state", "").lower() == "connected"
      packet_attached = str(self._modem_3gpp().get("packet-service-state", "")).lower() == "attached"
      return {
        'sim_id': str(sim_props.get("iccid", "")),
        'mcc_mnc': str(sim_props.get("operator-code", "")),
        'network_type': ["Unknown"],
        'sim_state': ["READY"],
        'data_connected': state_ok or packet_attached or self._wwan0_has_ipv4(),
      }

  def get_imei(self, slot):
    if slot != 0:
      return ""
    with self._lock:
      if imei := self._modem_generic().get("equipment-identifier"):
        return str(imei)
    mac = subprocess.run(["cat", "/sys/class/net/wlan0/address"], capture_output=True, text=True).stdout.strip()
    return hashlib.sha256(mac.replace(":", "").replace("-", "").encode()).hexdigest()[:15]

  def get_network_info(self):
    with self._lock:
      try:
        raw = subprocess.run(["mmcli", "-m", "0", "--command=AT+QNWINFO"],
                             capture_output=True, text=True, timeout=2).stdout
        if raw and "response: '" in raw:
          m = raw.split("response: '")[1].split("'")[0]
          if m.startswith('+QNWINFO: '):
            info_list = m.replace('+QNWINFO: ', '').replace('"', '').split(',')
            if len(info_list) == 4:
              ex_raw = subprocess.run(["mmcli", "-m", "0", '--command=AT+QENG="servingcell"'],
                                      capture_output=True, text=True, timeout=2).stdout
              ex = ex_raw.split("response: '")[1].split("'")[0] if "response: '" in ex_raw else ""
              return {
                'technology': info_list[0], 'operator': info_list[1],
                'band': info_list[2], 'channel': int(info_list[3]),
                'extra': ex.replace('+QENG: "servingcell",', '').replace('"', ''),
                'state': self._modem_generic().get("state", "unknown").upper(),
              }
      except Exception:
        pass
    return None

  def parse_strength(self, percentage):
    if percentage < 25:
      return NetworkStrength.poor
    if percentage < 50:
      return NetworkStrength.moderate
    if percentage < 75:
      return NetworkStrength.good
    return NetworkStrength.great

  def get_network_strength(self, network_type):
    with self._lock:
      if network_type == NetworkType.wifi:
        if out := self._run_nmcli(["-t", "-f", "IN-USE,SIGNAL", "dev", "wifi"]):
          for line in out.splitlines():
            if line.startswith('*') and len(parts := line.split(':')) > 1:
              return self.parse_strength(int(parts[-1]))
      elif network_type != NetworkType.none:
        if quality := self._modem_generic().get("signal-quality", {}).get("value", 0):
          return self.parse_strength(int(quality))
    return NetworkStrength.unknown

  def get_network_metered(self, network_type) -> bool:
    return network_type in (NetworkType.cell2G, NetworkType.cell3G, NetworkType.cell4G, NetworkType.cell5G)

  def get_modem_version(self):
    with self._lock:
      return str(self._modem_generic().get("revision", "")) or None

  def get_modem_temperatures(self):
    with self._lock:
      try:
        res = subprocess.run(["mmcli", "-m", "0", "--command=AT+QTEMP"],
                             capture_output=True, text=True, timeout=5).stdout
        if "response: '" in res:
          return list(map(int, res.split("response: '")[1].split("'")[0].split(' ')[1].split(',')))
      except (IndexError, ValueError, Exception):
        pass
    return []

  def get_modem_data_usage(self):
    try:
      with open("/sys/class/net/wwan0/statistics/tx_bytes") as f:
        tx = int(f.read().strip())
      with open("/sys/class/net/wwan0/statistics/rx_bytes") as f:
        rx = int(f.read().strip())
      return tx, rx
    except Exception:
      return -1, -1

  def get_networks(self):
    r = {}
    if (wlan := iwlist.scan()) is not None:
      r['wlan'] = wlan
    if (lte := self.get_network_info()) and 'LTE' in (ex := lte['extra']):
      ex_list = ex.split(',')
      try:
        r['lte'] = [{
          "mcc": int(ex_list[3]),
          "mnc": int(ex_list[4]),
          "cid": int(ex_list[5], 16),
          "nmr": [{"pci": int(ex_list[6]), "earfcn": int(ex_list[7])}],
        }]
      except (ValueError, IndexError):
        pass
    return r

  # -- modem / hardware config --

  def shutdown(self):
    subprocess.run(["sudo", "poweroff"], check=False)

  def get_thermal_config(self):
    return ThermalConfig(
      cpu=[ThermalZone("bigcore0-thermal", 1000), ThermalZone("bigcore1-thermal", 1000)],
      gpu=[ThermalZone("gpu-thermal", 1000), ThermalZone("npu-thermal", 1000)],
      memory=ThermalZone("center-thermal", 1000),
      pmic=[ThermalZone("soc-thermal", 1000), ThermalZone("center-thermal", 1000)],
    )

  def set_power_save(self, powersave_enabled):
    for i in range(5, 8):
      sudo_write('0' if powersave_enabled else '1', f'/sys/devices/system/cpu/cpu{i}/online')
    for n in ('0', '4'):
      sudo_write('ondemand' if powersave_enabled else 'performance', f'/sys/devices/system/cpu/cpufreq/policy{n}/scaling_governor')

    # *** GPU (Mali): 300 MHz + simple_ondemand in power save, else 1000 MHz + performance ***
    _gpu_devfreq = "/sys/class/devfreq/fb000000.gpu"
    if os.path.isfile(f"{_gpu_devfreq}/governor"):
      if powersave_enabled:
        sudo_write("300000000", f"{_gpu_devfreq}/max_freq")
        sudo_write("simple_ondemand", f"{_gpu_devfreq}/governor")
      else:
        sudo_write("1000000000", f"{_gpu_devfreq}/max_freq")
        sudo_write("performance", f"{_gpu_devfreq}/governor")

  def get_gpu_usage_percent(self):
    try:
      with open("/sys/class/devfreq/fb000000.gpu/load", "r") as f:
        return int(float((s := f.read().strip()).split("@")[0] if "@" in s else s))
    except Exception:
      return 0

  def get_npu_usage_percent(self):
    if npu_load := sudo_read("/sys/kernel/debug/rknpu/load"):
      try:
        return [int(x.split('%')[0]) for x in npu_load.split() if '%' in x]
      except ValueError:
        pass
    return [0, 0, 0]

  def initialize_hardware(self):
    os.system("sudo chmod -R a+r /sys/class/net/wwan0/statistics/")
    subprocess.run(["sudo", "chmod", "a+w", "/dev/kmsg"], check=False)

    sudo_write("f", "/proc/irq/default_smp_affinity")

    sudo_write("userspace", "/sys/class/devfreq/fdab0000.npu/governor")
    sudo_write("1000000000", "/sys/class/devfreq/fdab0000.npu/userspace/set_freq")
    sudo_write("userspace", "/sys/class/devfreq/dmc/governor")
    sudo_write("2112000000", "/sys/class/devfreq/dmc/userspace/set_freq")

  def configure_modem(self):
    with self._lock:
      sim_info = self.get_sim_info() or {}
      mcc_mnc = str(sim_info.get('mcc_mnc', '')).strip()

    os.system("bash /usr/kommu/lte/wwan0-setup.sh " + mcc_mnc)

    for cmd in [
      'AT+QNVW=5280,0,"0102000000000000"',
      'AT+QNVFW="/nv/item_files/ims/IMS_enable",00',
      'AT+QNVFW="/nv/item_files/modem/mmode/ue_usage_setting",01',
    ]:
      try:
        subprocess.run(["mmcli", "-m", "0", f"--command={cmd}"], capture_output=True, timeout=5)
      except Exception:
        pass

    os.system("sudo ip route del default dev wwan0 2>/dev/null || true")

  def get_cellular_display_status(self) -> dict:
    tx, rx = self.get_modem_data_usage()
    out = {
      "sim_present": False,
      "data_session_up": False,
      "modem_state": "unknown",
      "technology": None,
      "operator": None,
      "wwan_tx_bytes": tx,
      "wwan_rx_bytes": rx,
      "summary": "Unknown",
    }

    with self._lock:
      try:
        modem_generic = self._modem_generic()
        if not modem_generic:
          out["summary"] = "Modem unavailable"
          out["modem_state"] = "unavailable"
          return out

        sim = self.get_sim_info()
        if sim is None:
          out["summary"] = "Modem unavailable"
          return out
        if sim.get("sim_state") == ["ABSENT"]:
          out["summary"] = "SIM not inserted"
          return out

        out["sim_present"] = True
        state = modem_generic.get("state", "unknown").lower()
        out["modem_state"] = state.upper()

        ninfo = self.get_network_info()
        if ninfo:
          out["technology"] = ninfo.get("technology")
          out["operator"] = ninfo.get("operator")

        data_up = bool(sim.get("data_connected")) or state == "connected"
        out["data_session_up"] = data_up

        if state == "failed":
          summary = "Modem error"
        elif state == "unknown":
          summary = "Modem state unknown"
        elif state == "locked":
          summary = "SIM locked (PIN required)"
        elif state in ("disabled", "disabling"):
          summary = "SIM inserted — modem disabled"
        elif state in ("initializing", "initialising", "enabling"):
          summary = "SIM inserted — modem starting"
        elif state == "searching":
          summary = "SIM inserted — searching for network"
        elif state == "registered" and not data_up:
          summary = "SIM inserted — registered, not activated"
        elif state == "connecting":
          summary = "SIM inserted — connecting data"
        elif state == "connected" or data_up:
          tech = (ninfo or {}).get("technology") or "Cellular"
          op = (ninfo or {}).get("operator") or ""
          summary = f"Data session active ({tech}"
          summary += f", {op}" if op else ""
          summary += ")"
        elif state == "disconnecting":
          summary = "SIM inserted — disconnecting data"
        else:
          summary = f"SIM inserted — {state.replace('_', ' ')}"

        out["summary"] = summary
        return out
      except Exception:
        out["summary"] = "Unknown"
        return out

  def has_internal_panda(self):
    return True


if __name__ == "__main__":
  t = Ka2()
  t.configure_modem()
  t.initialize_hardware()
  t.set_power_save(False)
