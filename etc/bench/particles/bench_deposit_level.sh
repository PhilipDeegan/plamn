#!/usr/bin/env bash
# every case of bench_deposit_level in its own process, pinned to the physical cores
#  (PLAMN_CORES, 0-7: one thread a core, no SMT siblings): see bench_deposit_level.cpp
#   mkn build -p bench_deposit_level -dKO -g 0 -x res/mkn/mpi
#   etc/bench/particles/bench_deposit_level.sh
set -eu
cd "$(dirname "$0")/../../.."
bin=bin/bench_deposit_level/plamn
cores=${PLAMN_CORES:-0-7}
for c in "AoSMapped serial" "AoSMapped pools" "SoAChunked serial" "SoAChunked pools" \
  "SoAChunked graph"; do
  taskset -c "$cores" "$bin" $c
done
