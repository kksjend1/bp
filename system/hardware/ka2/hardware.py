import hashlib
import json
import os
import subprocess
import threading
from pathlib import Path

from cereal import log
from openpilot.common.gpio import get_irqs_for_action
from openpilot.system.hardware.base import HardwareBase, ThermalConfig, ThermalZone

# Use nmcli/mmcli subprocesses to prevent "malloc unaligned fastbin chunk detected" thread-unsafe C-library D-Bus errors.
NM_GSM_ROUTE_METRIC = "900"
NM_WIFI_ROUTE_METRIC = "50"

# Persistent log when openpilot runs LTE bring-up (survives SSH loss; see wwan0-setup.sh).
_WWAN_CONFIGURE_LOG = "/data/wwan0_configure.log"
_WWAN_LOG_MAX_BYTES = 2 * 1024 * 1024

NetworkType = log.DeviceState.NetworkType
NetworkStrength = log.DeviceState.NetworkStrength

def _wwan_configure_log_append(chunk: str) -> None:
  try:
    if os.path.isfile(_WWAN_CONFIGURE_LOG) and os.path.getsize(_WWAN_CONFIGURE_LOG) >= _WWAN_LOG_MAX_BYTES:
      os.replace(_WWAN_CONFIGURE_LOG, f"{_WWAN_CONFIGURE_LOG}.1")
    with open(_WWAN_CONFIGURE_LOG, "a", encoding="utf-8", errors="replace") as f:
      f.write(chunk)
      if chunk and not chunk.endswith("\n"):
        f.write("\n")
  except Exception:
    pass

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
  def __init__(self):
    super().__init__()
    self._lock = threading.RLock()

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

  def get_os_version(self):
    with open("/VERSION") as f:
      return f.read().strip()

  def get_device_type(self):
    return "ka2"

  def get_sound_card_online(self):
    # ka2 sound card is always online
    return True

  def reboot(self, reason=None):
    subprocess.run(["sudo", "reboot"], check=False)

  def uninstall(self):
    Path("/data/__system_reset__").touch()
    os.sync()
    self.reboot()

  def get_current_power_draw(self):
    # Same I2C power monitor (e.g. ina3221) at 0-0040 as in power_monitor.py; power1_input is microwatts
    return HardwareBase.read_param_file("/sys/bus/i2c/devices/0-0040/hwmon/hwmon1/power1_input", int, 0) / 1e6

  def get_som_power_draw(self):
    # KA2 has no separate SoM power rail sensor (unlike TICI BMS); total draw is from get_current_power_draw
    return 0

  def get_screen_brightness(self):
    return 0

  def set_screen_brightness(self, percentage):
    pass

  def get_serial(self):
    try:
      if out := subprocess.run(["grep", "Serial", "/proc/cpuinfo"], capture_output=True, text=True).stdout:
        return out.split(':')[-1].strip()
    except Exception:
      pass
    return ""

  def get_network_type(self):
    with self._lock:
      if not (out := self._run_nmcli(["-t", "-f", "TYPE,STATE", "connection", "show", "--active"])):
        return NetworkType.none

      if "ethernet" in (primary := out.splitlines()[0].split(':')[0]):
        return NetworkType.ethernet
      if "wireless" in primary:
        return NetworkType.wifi

      if "lte" in (access_tech := self._run_mmcli_json(["-m", "0"]).get("modem", {}).get("generic", {}).get("access-technologies", "").lower()):
        return NetworkType.cell4G
      if any(x in access_tech for x in ("umts", "hspa")):
        return NetworkType.cell3G
      return NetworkType.cell2G

  def get_sim_info(self):
    with self._lock:
      modem_generic = self._run_mmcli_json(["-m", "0"]).get("modem", {}).get("generic", {})
      if not (sim_path := modem_generic.get("sim")) or sim_path == "/":
        return {
          'sim_id': '',
          'mcc_mnc': None,
          'network_type': ["Unknown"],
          'sim_state': ["ABSENT"],
          'data_connected': False
        }

      sim_props = self._run_mmcli_json(["-i", sim_path.split('/')[-1]]).get("sim", {}).get("properties", {})
      return {
        'sim_id': str(sim_props.get("sim-identifier", "")),
        'mcc_mnc': str(sim_props.get("operator-identifier", "")),
        'network_type': ["Unknown"],
        'sim_state': ["READY"],
        'data_connected': modem_generic.get("state", "").lower() == "connected",
      }

  def get_imei(self, slot):
    if slot != 0:
      return ""
    with self._lock:
      if imei := self._run_mmcli_json(["-m", "0"]).get("modem", {}).get("generic", {}).get("equipment-identifier"):
        return str(imei)

    # Generate fake 15 digit imei from wlan0 mac address
    mac = subprocess.run(["cat", "/sys/class/net/wlan0/address"], capture_output=True, text=True).stdout.strip()
    return hashlib.sha256(mac.replace(":", "").replace("-", "").encode()).hexdigest()[:15]

  def get_network_info(self):
    with self._lock:
      try:
        if (raw := subprocess.run(["mmcli", "-m", "0", "--command=AT+QNWINFO"],
                                  capture_output=True, text=True, timeout=2).stdout) and "response: '" in raw:
          if (m := raw.split("response: '")[1].split("'")[0]).startswith('+QNWINFO: ') and (
              len(info_list := m.replace('+QNWINFO: ', '').replace('"', '').split(',')) == 4):
            ex_raw = subprocess.run(["mmcli", "-m", "0", '--command=AT+QENG="servingcell"'],
                                    capture_output=True, text=True, timeout=2).stdout
            ex = ex_raw.split("response: '")[1].split("'")[0] if "response: '" in ex_raw else ""
            state = self._run_mmcli_json(["-m", "0"]).get("modem", {}).get("generic", {}).get("state", "unknown")
            return {
              'technology': info_list[0], 'operator': info_list[1],
              'band': info_list[2], 'channel': int(info_list[3]),
              'extra': ex.replace('+QENG: "servingcell",', '').replace('"', ''),
              'state': state.upper()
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
        if quality := self._run_mmcli_json(["-m", "0"]).get("modem", {}).get("generic", {}).get("signal-quality", {}).get("value", 0):
          return self.parse_strength(int(quality))
    return NetworkStrength.unknown

  def get_modem_version(self):
    with self._lock:
      return str(self._run_mmcli_json(["-m", "0"]).get("modem", {}).get("generic", {}).get("revision", ""))

  def get_modem_temperatures(self):
    with self._lock:
      if "response: '" in (res := subprocess.run(["mmcli", "-m", "0", "--command=AT+QTEMP"], capture_output=True, text=True, timeout=5).stdout):
        try:
          return list(map(int, res.split("response: '")[1].split("'")[0].split(' ')[1].split(',')))
        except (IndexError, ValueError):
          pass
    return []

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
    # *** CPU config ***
    # Offline big cluster, leave core 4 online for boardd
    for i in range(5, 8):
      sudo_write('0' if powersave_enabled else '1', f'/sys/devices/system/cpu/cpu{i}/online')
    for n in ('0', '4'):
      sudo_write('ondemand' if powersave_enabled else 'performance', f'/sys/devices/system/cpu/cpufreq/policy{n}/scaling_governor')

    # *** GPU (Mali): 300 MHz + simple_ondemand in power save, else 1000 MHz + performance ***
    _gpu_devfreq = "/sys/class/devfreq/fb000000.gpu"
    if os.path.isfile(f"{_gpu_devfreq}/governor"):
      sudo_write("300000000" if powersave_enabled else "1000000000", f"{_gpu_devfreq}/max_freq")
      sudo_write("simple_ondemand" if powersave_enabled else "performance", f"{_gpu_devfreq}/governor")

    # *** IRQ config ***
    pass

    # boardd core
    #affine_irq(4, "spi_geni")          # SPI
    #affine_irq(4, "xhci-hcd:usb3")     # aux panda USB (or potentially anything else on USB)
    #if "tici" in self.get_device_type():
    #  affine_irq(4, "xhci-hcd:usb1")   # internal panda USB (also modem)

    # GPU
    #affine_irq(5, "kgsl-3d0")

    # camerad core
    #camera_irqs = ("cci", "cpas_camnoc", "cpas-cdm", "csid", "ife", "csid-lite", "ife-lite")
    #for n in camera_irqs:
    #  affine_irq(5, n)

  def get_gpu_usage_percent(self):
    # Mali devfreq exposes load as "percent@freqHz" (e.g. "0@300000000Hz")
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
    # Grant read permissions to statistics files once at boot
    os.system("sudo chmod -R a+r /sys/class/net/wwan0/statistics/")

    # Allow thermald to write engagement status to kmsg
    subprocess.run(["sudo", "chmod", "a+w", "/dev/kmsg"], check=False)

    # Ensure fan gpio is enabled so fan runs until shutdown, also turned on at boot by the ABL
    # TODO gpio_init(GPIO.SOM_ST_IO, True)
    # TODO gpio_set(GPIO.SOM_ST_IO, 1)

    # *** IRQ config ***

    # Mask off big cluster from default affinity
    sudo_write("f", "/proc/irq/default_smp_affinity")

    # Move these off the default core
    #affine_irq(1, "msm_drm")   # display
    #affine_irq(1, "msm_vidc")  # encoders
    #affine_irq(1, "i2c_geni")  # sensors

    # Initialise cpu, ddr and npu governors
    # TODO see if cpu and ddr needed
    sudo_write("userspace", "/sys/class/devfreq/fdab0000.npu/governor")
    sudo_write("1000000000", "/sys/class/devfreq/fdab0000.npu/userspace/set_freq")
    sudo_write("userspace", "/sys/class/devfreq/dmc/governor")
    sudo_write("2112000000", "/sys/class/devfreq/dmc/userspace/set_freq")

  def configure_modem(self):
    with self._lock:
      sim_info = self.get_sim_info() or {}
      mcc_mnc = str(sim_info.get('mcc_mnc', '')).strip()
      try:
        # get manufacturer via mmcli json to avoid dbus malloc errors
        manufacturer = self._run_mmcli_json(["-m", "0"]).get("modem", {}).get("generic", {}).get("manufacturer")
      except Exception:
        manufacturer = None

      # setup wwan0 interface
      os.system("bash /usr/kommu/lte/wwan0-setup.sh " + mcc_mnc)

      cmds = [
        # configure modem as data-centric
        'AT+QNVW=5280,0,"0102000000000000"',
        'AT+QNVFW="/nv/item_files/ims/IMS_enable",00',
        'AT+QNVFW="/nv/item_files/modem/mmode/ue_usage_setting",01',
      ]
      for cmd in cmds:
        try:
          subprocess.run(["mmcli", "-m", "0", f"--command={cmd}"], capture_output=True, timeout=5)
        except Exception:
          pass

      try:
        # fallback: directly remove default route if modem connects with one
        os.system("sudo ip route del default dev wwan0 2>/dev/null || true")
      except Exception:
        pass

  def _nmcli_prefer_wifi_default_route(self):
    if out := self._run_nmcli(["-t", "-f", "NAME,TYPE", "con", "show"]):
      for line in out.splitlines():
        if len(parts := line.split(':')) == 2 and parts[1] == "gsm":
          subprocess.run(["sudo", "nmcli", "con", "mod", parts[0], "ipv4.route-metric", NM_GSM_ROUTE_METRIC], check=False)

    if (active_wlan := self._run_nmcli(["-t", "-f", "GENERAL.CONNECTION", "dev", "show", "wlan0"])) and "GENERAL.CONNECTION:" in active_wlan:
      if (con_name := active_wlan.split(':')[-1].strip()) and con_name != "--":
        subprocess.run(["sudo", "nmcli", "con", "mod", con_name, "ipv4.route-metric", NM_WIFI_ROUTE_METRIC], check=False)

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

    state_map = {
      "failed": "FAILED",
      "unknown": "UNKNOWN",
      "initializing": "INITIALIZING",
      "initialising": "INITIALIZING",
      "locked": "LOCKED",
      "disabled": "DISABLED",
      "disabling": "DISABLING",
      "enabling": "ENABLING",
      "enabled": "ENABLED",
      "searching": "SEARCHING",
      "registered": "REGISTERED",
      "disconnecting": "DISCONNECTING",
      "connecting": "CONNECTING",
      "connected": "CONNECTED",
    }

    with self._lock:
      try:
        if not (modem_generic := self._run_mmcli_json(["-m", "0"]).get("modem", {}).get("generic", {})):
          out["summary"] = "Modem unavailable"
          out["modem_state"] = "unavailable"
          return out

        if (sim := self.get_sim_info()) is None:
          out["summary"] = "Modem unavailable"
          return out

        if sim.get("sim_state") == ["ABSENT"]:
          out["summary"] = "SIM not inserted"
          return out

        out["sim_present"] = True

        state_str = str(modem_generic.get("state", "unknown")).strip()
        state = state_map.get(state_str, state_str.upper().replace("-", "_"))
        out["modem_state"] = state

        ninfo = None
        try:
          ninfo = self.get_network_info()
        except Exception:
          pass

        if ninfo:
          out["technology"] = ninfo.get("technology")
          out["operator"] = ninfo.get("operator")

        data_up = bool(sim.get("data_connected")) or state == "CONNECTED"
        out["data_session_up"] = data_up

        if state == "FAILED":
          summary = "Modem error"
        elif state == "UNKNOWN":
          summary = "Modem state unknown"
        elif state == "LOCKED":
          summary = "SIM locked (PIN required)"
        elif state in ("DISABLED", "DISABLING"):
          summary = "SIM inserted — modem disabled"
        elif state in ("INITIALIZING", "ENABLING"):
          summary = "SIM inserted — modem starting"
        elif state == "SEARCHING":
          summary = "SIM inserted — searching for network"
        elif state == "REGISTERED" and not data_up:
          summary = "SIM inserted — registered, no data session (not activated)"
        elif state == "CONNECTING":
          summary = "SIM inserted — connecting data"
        elif state == "CONNECTED" or data_up:
          tech = (ninfo or {}).get("technology") or "Cellular"
          op = (ninfo or {}).get("operator") or ""
          summary = f"Data session active ({tech}"
          summary += f", {op}" if op else ""
          summary += ")"
        elif state == "DISCONNECTING":
          summary = "SIM inserted — disconnecting data"
        else:
          summary = f"SIM inserted — {state.lower().replace('_', ' ')}"

        if tx >= 0 and rx >= 0:
          summary += f" · ↑{tx / 1e6:.1f} ↓{rx / 1e6:.1f} MB (wwan cumulative)"

        out["summary"] = summary
        return out
      except Exception:
        out["summary"] = "Unknown"
        return out

  def get_modem_data_usage(self):
    try:
      with open("/sys/class/net/wwan0/statistics/tx_bytes") as f:
        tx = int(f.read().strip())
      with open("/sys/class/net/wwan0/statistics/rx_bytes") as f:
        rx = int(f.read().strip())
      return tx, rx
    except Exception:
      return -1, -1

  def has_internal_panda(self):
    return True

  def reset_internal_panda(self):
    #gpio_init(GPIO.STM_RST_N, True)
    #gpio_set(GPIO.STM_RST_N, 1)
    #time.sleep(1)
    #gpio_set(GPIO.STM_RST_N, 0)
    pass

  def recover_internal_panda(self):
    #gpio_init(GPIO.STM_RST_N, True)
    #gpio_init(GPIO.STM_BOOT0, True)
    #gpio_set(GPIO.STM_RST_N, 1)
    #gpio_set(GPIO.STM_BOOT0, 1)
    #time.sleep(0.5)
    #gpio_set(GPIO.STM_RST_N, 0)
    #time.sleep(0.5)
    #gpio_set(GPIO.STM_BOOT0, 0)
    pass

  def booted(self):
    return True

if __name__ == "__main__":
  t = Ka2()
  t.configure_modem()
  t.initialize_hardware()
  t.set_power_save(False)
