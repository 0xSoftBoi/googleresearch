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
for f in ETTh1 ETTh2 ETTm1 ETTm2; do
  [ -f "raw/$f.csv" ] || curl -sL -o "raw/$f.csv" \
    "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/$f.csv" &
done
if [ ! -f raw/exchange_rate.txt ]; then
  curl -sL -o raw/exchange_rate.txt.gz \
    "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/exchange_rate/exchange_rate.txt.gz" &
fi
wait
[ -f raw/exchange_rate.txt.gz ] && gunzip -f raw/exchange_rate.txt.gz
ls -la raw

[ "$large" = 1 ] || exit 0

# Unpacks to a temporary name first, so an interrupted or failed download
# never leaves a file that a later run would take for a complete one.
fetch_large() {
  local out="raw/$(basename "$1").txt"
  [ -f "$out" ] && return 0
  if curl -fsSL --retry 3 -o "$out.gz.part" \
      "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/$1.txt.gz" \
    && gunzip -c "$out.gz.part" > "$out.part" && mv "$out.part" "$out"; then
    rm -f "$out.gz.part"
  else
    rm -f "$out.gz.part" "$out.part"
    echo "download failed: $1" >&2
    return 1
  fi
}

pids=()
for f in electricity/electricity traffic/traffic solar-energy/solar_AL; do
  fetch_large "$f" &
  pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
ls -la raw
exit "$failed"
