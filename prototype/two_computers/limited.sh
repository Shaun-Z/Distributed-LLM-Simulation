#!/bin/sh
# Runs start.sh on a shared server: on the 4 processor threads that are least busy now, and with
# this folder as its home directory, so that nothing is written outside it.
#     sh limited.sh UV_PROGRAM [--model]
set -eu
umask 077
cd -- "$(dirname -- "$0")"
here=$PWD
uv=$1
shift
busy() { awk '/^cpu[0-9]/ {print substr($1, 4), $2 + $3 + $4 + $7 + $8}' /proc/stat; }
busy >before.txt
sleep 1
four=$(busy | awk 'NR == FNR {b[$1] = $2; next} {print $2 - b[$1], $1}' before.txt - |
    sort -n | head -n 4 | awk '{printf "%s%s", s, $2; s = ","}')
rm before.txt
mkdir -p home bin tmp
ln -sf "$uv" bin/uv
echo "processor threads used here: $four"
exec env -i HOME="$here/home" TMPDIR="$here/tmp" PATH="$here/bin:/usr/bin:/bin" \
    CUDA_VISIBLE_DEVICES= taskset -c "$four" sh ./start.sh "$@"
