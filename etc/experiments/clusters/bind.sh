#!/usr/bin/env bash
# bind.sh "cpus of rank 0" "cpus of rank 1" ... -- cmd: each rank on its cpus (taskset), by
#  OMPI_COMM_WORLD_RANK; under mpirun --bind-to none
sets=()
while [ "$1" != "--" ]; do
    sets+=("$1")
    shift
done
shift
exec taskset -c "${sets[${OMPI_COMM_WORLD_RANK:-0}]}" "$@"
