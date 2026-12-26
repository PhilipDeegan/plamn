#!/usr/bin/env bash
# what CI runs (build_nix.yml, format.yml), locally: before marking a PR ready, instead of
# spending Actions minutes. From the repository root; JOBS=8 compile jobs by default;
# PYPHARE: the checkout pyphare is imported from (default /mkn/git/phare/wrangler: CI's).
#   res/ci/local.sh [base, default origin/next if it exists, else origin/master]
set -euo pipefail
BASE=${1:-$(git rev-parse -q --verify origin/next >/dev/null && echo origin/next || echo origin/master)}
J=${JOBS:-8}
PYPHARE=${PYPHARE:-/mkn/git/phare/wrangler}
mb=$(git merge-base "$BASE" HEAD)

step() { echo; echo "== $*"; }

# warnings as CI's: -W 9 (-Wall -Wextra -pedantic -Werror with gcc), unused parameters and
#  variables allowed, and strict aliasing a warning only (nanobind's sources)
W=(-W 9 -a "-Wno-unused-parameter -Wno-unused-variable -Wno-error=strict-aliasing")

# every build output (damn's too) from this run: no library left from an older build, as a .so an
#  -lname would pick over the .a just built. ccache keeps the rebuild cheap
step "clean"
mkn clean -dp test_plamn_core -x res/mkn/thrust
mkn clean -dp py_sim -x res/mkn/mpi

# every test through phlop, a hung one killed: the C++ tests' res/phlop/, the python tests' tst/
step "core tests"
mkn build -p test_plamn_core -dKO -t "$J" "${W[@]}" -x res/mkn/thrust
mkn build -p test_plamn -dKO -t "$J" "${W[@]}" -x res/mkn/thrust
python3 -m phlop.run.test_cases -i res/phlop/core -c 4

step "slow tests compile (CI's slow.yml runs them)"
mkn build -p test_plamn_core_slow -dKO -t "$J" "${W[@]}" -x res/mkn/mpi

step "python modules (1D, 2D; 1D MHD only)"
./mkn.py --dim 1 2 -- "${W[@]}"
./mkn.py --mhd --no-etc -- "${W[@]}"
./mkn.py --coupled --no-etc --dim 1 -- "${W[@]}" # MHD under hybrid (test_coupled)
./mkn.py --no-etc --dim 1 --layout AoSCMTS -- "${W[@]}" # a tiled layout builds (slow.yml's tiled rows)
./mkn.py --no-etc --dim 1 --layout SoAChunked AoS4SoAChunked -- "${W[@]}" # the chunked restarts

step "C++ diagnostics tests (embedded python): 1 rank, then 3"
export PYTHONPATH=.:$PYPHARE/pyphare:tst/plamn/python # the embedded python imports pyphare
mkn build -p test_plamn_diagnostics -dKO -t "$J" "${W[@]}" -x res/mkn/mpi
python3 -m phlop.run.test_cases -i res/phlop/diagnostics -c 4 --tags mpi,@

step "python tests: one process each, the 1 and 3 rank cases at the same time (as CI)"
python3 -m phlop.run.test_cases -i tst -c 4 --tags mpi,@

step "timing tests: each alone, after (tst/plamn/python/.phlop.exec.yaml's timing phase)"
python3 -m phlop.run.test_cases -i tst/plamn/python -c 4 --phases timing --tags timing

step "clang-format (the files changed, whole: as CI)"
changed=$(git diff --name-only --diff-filter=ACMR "$mb" -- inc src tst etc | grep -E '\.(c|cc|cpp|h|hpp|ipp|cu)$' || true)
if [ -n "$changed" ] && ! clang-format-22 --dry-run -Werror $changed; then
  echo "clang-format would change files: clang-format-22 -i $(echo $changed)"
  exit 1
fi

step "iwyu (every header compiles; applying its fixes changes nothing)"
mkn build -dKOqp iwyu_fix -t "$J" -Wx res/mkn/mpi > iwyu.log 2>&1 || { cat iwyu.log; exit 1; }
# a header iwyu cannot compile gets no suggestions: checked only if it compiles
if grep -q " error:" iwyu.log; then grep " error:" iwyu.log | sort -u; exit 1; fi
git diff --exit-code -- inc src tst

step "clang-tidy (changed lines)"
python3 res/ci/compile_db.py test_plamn_core,test_plamn,py_etc,py_sim -dKO -x res/mkn/mpi
git diff -U0 "$mb" -- inc src tst \
  | clang-tidy-diff-22.py -clang-tidy-binary clang-tidy-22 -p1 -path . -j "$J" -quiet \
                          -iregex '.*\.(c|cc|cpp|h|hpp|ipp)' || true

echo; echo "== all done"
