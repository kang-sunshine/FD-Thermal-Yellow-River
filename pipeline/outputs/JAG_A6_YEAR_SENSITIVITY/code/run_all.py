"""Reproduce A6-YEAR, retaining validated checkpoints if present."""
import argparse
import sys,subprocess
from pathlib import Path
if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    for script in ('fit','separation','evaluate','verify'):
        subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).with_name(script+'.py'))],check=True)

