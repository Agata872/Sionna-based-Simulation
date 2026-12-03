#!/usr/bin/env bash
# DFH-20261203-02 外层包装：timeout 保护；真实退出码写入结果目录 exit_code，stdout/stderr 写 stdout.txt。
# 用法（任意 cwd）：run64.sh <结果目录名> <超时秒> <脚本.py> [参数…]；脚本在本目录下运行。
# 结果目录已存在且非空时直接退出（不写 exit_code，不覆盖历史结果）。
set -u
DIR="$1"; TO="$2"; shift 2
HERE="$(cd "$(dirname "$0")" && pwd)"
TOPIC="$(cd "$HERE/../.." && pwd)"
RES="$TOPIC/results/$DIR"
PY="$(cd "$TOPIC/../.." && pwd)/.venv/bin/python"
if [ -d "$RES" ] && [ -n "$(ls -A "$RES")" ]; then
  echo "结果目录 $RES 已存在且非空，拒绝运行" >&2
  exit 3
fi
OUT="$TOPIC/results/.${DIR}.stdout"
cd "$HERE"
echo "start $(date -u +%FT%TZ) wrapper_pid $$ timeout ${TO}s cmd: $PY -B $*" > "$OUT"
timeout --signal=TERM --kill-after=30 "$TO" "$PY" -B "$@" >> "$OUT" 2>&1
ec=$?
echo "end $(date -u +%FT%TZ) exit $ec" >> "$OUT"
mkdir -p "$RES"
mv "$OUT" "$RES/stdout.txt"
echo "$ec" > "$RES/exit_code"
exit "$ec"
