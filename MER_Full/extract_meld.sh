#!/usr/bin/env bash
set -euo pipefail
cd "${KLTN_DATA:-$(dirname "$0")/../data}/meld/MELD.Raw"
for s in dev test train; do tar xzf "$s.tar.gz"; done
for d in */; do echo "$d $(ls "$d" | grep -c mp4)"; done
