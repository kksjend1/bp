# Live Tune Plotter (on-demand)

Lightweight on-device HTTP server + browser UI to live-plot:

- **Numeric display**: `carState.vEgo` vs `carState.vCruise`
- **Plot 1**: `carOutput.customController.p/i/f` (custom wrapper PID)
- **Plot 2**: `controlsState.upAccelCmd/uiAccelCmd/ufAccelCmd`
- **Plot 3**: `carOutput.customController.stockCmd` (`stockAccCmd`)

Both plot y-axes are fixed to `[-3.5, 3.5]`.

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

