#!/usr/bin/env bash
# test-seti/ ile modeli çalıştırır, CIKTI_DIZINI/sonuc.json yazar (internetsiz).
set -euo pipefail
python3 src/degerlendir.py --test-seti "$TEST_SETI" --model model --sonuc "$CIKTI_DIZINI/sonuc.json"
