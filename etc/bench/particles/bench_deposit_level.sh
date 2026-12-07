#!/usr/bin/env bash
# every case of bench_deposit_level in its own process, pinned to the physical cores
#  (PLAMN_CORES, 0-7: one thread a core, no SMT siblings): see bench_deposit_level.cpp
#   mkn build -p bench_deposit_level -dKO -g 0 -x res/mkn/mpi
#   etc/bench/particles/bench_deposit_level.sh
# a case is timed only if it deposited what the first did: its four moment sums against the first
#  case's, within PLAMN_ATOL (the same particles, the sums in another order: ~6e-14 seen in 3D);
#  the max difference printed, a mismatch fails the run
set -euo pipefail
cd "$(dirname "$0")/../../.."
bin=bin/bench_deposit_level/plamn
cores=${PLAMN_CORES:-0-7}
atol=${PLAMN_ATOL:-1e-13}
out=$(mktemp)
trap 'rm -f "$out"' EXIT
for c in "AoSMapped serial" "AoSMapped pools" "SoAChunked serial" "SoAChunked pools" \
  "SoAChunked graph" "SoAChunkedWinTS serial" "SoAChunkedWinTS pools" "SoAChunkedWinTS graph"; do
  taskset -c "$cores" "$bin" $c | tee -a "$out"
done
awk -v atol="$atol" '
  function abs(x) { return x < 0 ? -x : x }
  / sums / {
    n = split(substr($0, index($0, " sums ") + 6), s, " ")
    for (i = 1; i <= n; ++i) # awk reads nan / inf as 0
      if (s[i] !~ /^[-+]?[0-9]/) { bad = 1; printf "NONFINITE %s %s: sum %d %s\n", $1, $2, i, s[i] }
    if (!seen++) { for (i = 1; i <= n; ++i) ref[i] = s[i]; first = $1 " " $2; next }
    for (i = 1; i <= n; ++i) {
      d = abs(s[i] - ref[i])
      if (d > worst) worst = d
      if (d > atol) { bad = 1; printf "MISMATCH %s %s: sum %d %s vs %s (%s)\n", $1, $2, i, s[i], ref[i], first }
    }
  }
  END {
    if (seen < 2) { print "checksums: fewer than two cases"; exit 1 }
    printf "checksums: %d cases against %s, max difference %.1e (atol %s)\n", seen, first, worst, atol
    exit bad
  }' "$out"
