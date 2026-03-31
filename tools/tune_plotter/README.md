# Live Tune Plotter (on-demand)

Lightweight on-device HTTP server + browser UI to live-plot:

- **Plot 1**: `carControl.actuators.accel` (a_target)
- **Plot 2**: `carOutput.customController.p/i/f` (custom wrapper PID)
- **Plot 3**: `controlsState.upAccelCmd/uiAccelCmd/ufAccelCmd`

## Run (on device)

From the openpilot repo root:

```bash
python3 tools/tune_plotter/server.py
```

Server always binds to `0.0.0.0:8080`.

Open in a browser:

- `http://<device_ip>:8080/`

## Optional flags

- `--sample-hz <Hz>`: backend sampling rate (default: 20)

