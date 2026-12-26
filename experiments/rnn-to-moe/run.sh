#!/bin/bash
# Keeps to this folder: its one extra package goes into ./lib, and nothing is installed anywhere else.
cd "$(dirname "$0")" || exit 1
python3 -m pip install -q --no-deps --target ./lib num2words
export PYTHONPATH="$PWD/lib"
python3 -u execute.py "$@" 2>&1 | tee run.log
