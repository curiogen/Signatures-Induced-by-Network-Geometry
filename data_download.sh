#!/usr/bin/env bash
# Fetch the empirical data that is not stored in the repository and verify all
# three input networks against the checksums used in the study.
#
#   Real World Data (citation)/cit-HepPh.txt         in the git repository; not in the Zenodo archive (SNAP cit-HepPh)
#   Real World Data (email-Enron)/email-Enron.txt    in the git repository; not in the Zenodo archive (SNAP email-Enron)
#   Real World Data (twitch)/twitch/DE/musae_DE_edges.csv
#                                                    downloaded from SNAP (twitch.zip)
#
# Any file that is missing is downloaded; the script stops if a checksum differs.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

CIT="Real World Data (citation)/cit-HepPh.txt"
EML="Real World Data (email-Enron)/email-Enron.txt"
TWI="Real World Data (twitch)/twitch/DE/musae_DE_edges.csv"

check() {  # file expected-sha256
  local got
  got=$(shasum -a 256 "$1" | cut -d' ' -f1)
  if [ "$got" = "$2" ]; then echo "  ok  $1"; else echo "  CHECKSUM MISMATCH  $1 ($got)"; exit 1; fi
}

if [ ! -f "$CIT" ]; then
  curl -fsSL --retry 3 https://snap.stanford.edu/data/cit-HepPh.txt.gz | gunzip -c > "$CIT"
fi
if [ ! -f "$EML" ]; then
  curl -fsSL --retry 3 https://snap.stanford.edu/data/email-Enron.txt.gz | gunzip -c > "$EML"
fi
if [ ! -f "$TWI" ]; then
  curl -fsSL --retry 3 -o "$tmp/twitch.zip" https://snap.stanford.edu/data/twitch.zip
  unzip -q "$tmp/twitch.zip" -d "$tmp/unzipped"
  mkdir -p "$(dirname "$TWI")"
  cp "$(find "$tmp/unzipped" -path '*DE/musae_DE_edges.csv' | head -1)" "$TWI"
fi

echo "verifying:"
check "$CIT" f031d7e711bdbd7afc2895025cd58ff37e59c953a5f38bc8312157bc4fc0f7c7
check "$EML" ea392d7a4cc24e0d43c16b078939e92aeb2950b6bbb14605dd31856a27273a82
check "$TWI" 54feaf3e3e70a485fe07f8611e4d2677841b97f77b8358204bcf4a48cc884d86
