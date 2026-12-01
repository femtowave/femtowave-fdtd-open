#!/usr/bin/env python3
"""Use the registered Example 5 plotter."""
from pathlib import Path
import runpy
import sys

if __name__ == '__main__':
    registered = Path(__file__).resolve().parents[1]/'registered/05_solar_absorber'
    sys.path.insert(0, str(registered))
    runpy.run_path(str(registered/'plot.py'),
                   run_name='__main__')
