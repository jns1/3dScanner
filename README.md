# Turntable Scanner

CLI-first vertical slice for scanning one machined part on a continuously rotating turntable.

## Setup

POSIX shell:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -e ".[dev]"
```

PowerShell:

```powershell
python3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## External Toolchain Contract

Set these environment variables before running the reconstruction and CAD stages:

- `DA3_COMMAND`
- `CADRILLE_COMMAND`
- `CAD_RECODE_COMMAND`

Each value must be a shell-style command string. The scanner will append the required input and output flags described in the design spec.

## End-To-End Run

```bash
scanner run-pipeline demo-part --scans-root runs
cat runs/demo-part/validation/summary.json
```

The summary will contain either:

- `"status": "cad_selected"` when one candidate validates successfully
- `"status": "mesh_only"` when the system falls back to mesh output
