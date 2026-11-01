#!/usr/bin/env python3
"""Run this source bundle through the selected, already configured Python runtime."""
from pathlib import Path
import runpy,sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'pipeline'))
from _modpath import setup
setup()
runpy.run_module('workflow',run_name='__main__')
