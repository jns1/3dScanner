# Turntable Scanner

CLI-first vertical slice for scanning one machined part on a continuously rotating turntable.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[dev]"
```

## External Toolchain Contract

Set these environment variables before running the reconstruction and CAD stages:

- `DA3_COMMAND`
- `CADRILLE_COMMAND`
- `CAD_RECODE_COMMAND`

Each value must be a shell-style command string. The scanner will append the required input and output flags described in the design spec.
