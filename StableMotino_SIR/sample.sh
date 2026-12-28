#!/bin/sh
set -eu
python sample.py --num 1 --ensemble-size 2 "$@"
if [ "$#" -eq 0 ] && [ -d ./DIR-D/testing/gt ]; then
    echo "1 step, 2 samples" >> ./metrics.txt
    python metric.py --results ./results --gts ./DIR-D/testing/gt >> ./metrics.txt
fi
