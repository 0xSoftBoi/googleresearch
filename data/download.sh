#!/usr/bin/env bash
# Downloads the public benchmark datasets used by the real-data notebook
# into data/raw/ (ETT electricity-transformer data + daily exchange rates).
#
# --large also fetches the electricity, traffic and solar corpora (~56 MB
# compressed, ~411 MB unpacked), used by `scripts/train_starter.py
# --large-corpus`. Like the exchange rates they come from
# github.com/laiguokun/multivariate-time-series-data (the LSTNet paper,
# arXiv:1703.07015). That repository has no licence file, so no licence is
# stated for these copies. Its README names the original sources: UCI
# ElectricityLoadDiagrams20112014, Caltrans PeMS (traffic) and NREL solar
# power data. Check their terms before redistributing the data or weights
# trained on it; nothing downloaded here is committed (data/raw is ignored).
set -euo pipefail
large=0
case "${1:-}" in
  "") ;;
  --large) large=1 ;;
  *) echo "usage: $0 [--large]" >&2; exit 2 ;;
esac
cd "$(dirname "$0")"
mkdir -p raw

# fetch URL NAME: saves URL as raw/NAME, unpacking .gz. Everything goes to a
# temporary name first and HTTP errors count as failures, so a failed or
# interrupted download never leaves a file that a later run would take for a
# complete one.
fetch() {
  local url="$1" out="raw/$2"
  [ -f "$out" ] && return 0
  if curl -fsSL --retry 3 -o "$out.download" "$url" && {
      case "$url" in
        *.gz) gunzip -c "$out.download" > "$out.part" ;;
        *) mv "$out.download" "$out.part" ;;
      esac
    } && mv "$out.part" "$out"; then
    rm -f "$out.download"
  else
    rm -f "$out.download" "$out.part"
    echo "download failed: $2" >&2
    return 1
  fi
}

ett="https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small"
lstnet="https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master"
pids=()
for f in ETTh1 ETTh2 ETTm1 ETTm2; do
  fetch "$ett/$f.csv" "$f.csv" & pids+=($!)
done
fetch "$lstnet/exchange_rate/exchange_rate.txt.gz" exchange_rate.txt & pids+=($!)
if [ "$large" = 1 ]; then
  for f in electricity/electricity traffic/traffic solar-energy/solar_AL; do
    fetch "$lstnet/$f.txt.gz" "$(basename "$f").txt" & pids+=($!)
  done
fi

failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
ls -la raw
exit "$failed"
