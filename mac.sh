set -eo pipefail
python mac.py "$1" data
time python profile_mac.py --model "$1" --train --data run/mac --mask-prompt --batch-size 1 --iters 16 --num-layers 4 --max-seq-length 3072 --learning-rate 0.0002 --adapter-path run/mac_adapter --steps-per-report 1 --val-batches 0 --grad-checkpoint
python mac.py "$1" base
python mac.py "$1" tuned
python score.py
