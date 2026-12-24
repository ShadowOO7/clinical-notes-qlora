#!/bin/bash
set -euo pipefail
mkdir -p run
if [ ! -d run/aci ]; then git clone https://github.com/wyim/aci-bench run/aci; fi
git -C run/aci checkout b909b2bb9cf1d19de08df15cddde7bd0179665e4
python prepare.py run/aci
python -m pip freeze > run/packages.txt
python experiment.py
python score.py | tee run/results.txt
bash export.sh
