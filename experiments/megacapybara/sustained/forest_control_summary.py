#!/usr/bin/env python3
"""Compatibility entry point; native implementation lives in tools/dflash."""
from pathlib import Path
import runpy
globals().update(runpy.run_path(str(Path(__file__).resolve().parents[3]/"tools/dflash/forest_control_summary.py"), run_name=__name__))
