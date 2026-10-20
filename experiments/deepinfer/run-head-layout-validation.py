#!/usr/bin/env python3
"""Separate processes preserve the process-lifetime FP8 layout decision."""
import subprocess,sys
fixture,plugin,model=sys.argv[1:]
for options in [['--old-proof'],[]]:
 subprocess.run([fixture,plugin,model,*options],check=True)
