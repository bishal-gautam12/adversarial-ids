"""Make an experiment driver runnable from anywhere.

Every driver in experiments/ imports `src` and reads/writes paths such as
"results/cicids2017/..." relative to the repository root. Importing this module
first (`import _bootstrap`) puts the repo root on sys.path and makes it the
working directory, so `python experiments/run_attacks.py` behaves the same
whether it is launched from the repo root or from inside experiments/.
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)
