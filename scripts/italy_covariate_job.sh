#!/usr/bin/env bash
# The whole section 19 run (docs/VERIFICATION.md) on a clean python:3.12 container:
#
#   docker run --rm python:3.12 bash -c '
#     git clone --depth 1 -b claude/italy-covariate-benchmark \
#       https://github.com/0xSoftBoi/googleresearch /work &&
#     bash /work/scripts/italy_covariate_job.sh'
#
# CPU only. Needs access to pypi.org, download.pytorch.org, huggingface.co and
# raw.githubusercontent.com. The result JSON is printed between the two marker
# lines, with its SHA-256 after them; if the run dies, what it finished is printed
# (with "complete": false). Extra arguments go to italy_covariate_benchmark.py.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT=results/italy_covariates.json

print_json() {
  status=$?
  if [ -f "$OUT" ]; then
    echo "===== BEGIN italy_covariates.json ====="
    cat "$OUT"
    echo "===== END italy_covariates.json ====="
    sha256sum "$OUT"
  else
    echo "no result file"
  fi
  echo "exit status $status"
}
trap print_json EXIT

export PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1 HF_HUB_DISABLE_PROGRESS_BARS=1
# The model packages section 18 was measured with.
pip install -q --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0"
pip install -q "chronos-forecasting==2.3.2" "transformers==5.24.1" -e ".[serve,chronos,test]"

# Covariate alignment, offline and with the real Chronos-2 weights, before any scoring.
python -m pytest -q -rs tests/test_backtest_covariates.py tests/test_adapters.py -k "covariate"

python scripts/italy_covariate_panel.py
python scripts/italy_covariate_benchmark.py "$@"
