#!/bin/sh
set -eu
python sample.py --num 1 --ensemble-size 2 "$@"
