#!/usr/bin/env bash
# Pin one MPI rank to one CPU with taskset, then start the program.
#
# Intel MPI's hydra launcher gives every rank MPI_LOCALRANKID and PMI_RANK in
# its environment. PIN_CPUS is a comma-separated list with one CPU per rank;
# rank r takes entry r. Used because Intel MPI's own pinning (I_MPI_PIN,
# I_MPI_PIN_DOMAIN) did not take effect on the hybrid i9-12900K: the rank map
# showed every rank on all 24 CPUs. taskset works on any Linux and the applied
# mask is logged to PIN_LOG so the report can quote it.
#
#   PIN_CPUS=0,2,4,6 PIN_LOG=map.txt I_MPI_PIN=0 mpirun -n 4 ./pinwrap.sh ./gemm_mpi 10000 3
IFS=, read -r -a CPUS <<< "${PIN_CPUS:?PIN_CPUS not set}"
r=${MPI_LOCALRANKID:-${PMI_RANK:-}}
if [ -z "$r" ] || [ -z "${CPUS[$r]:-}" ]; then
  echo "pinwrap: no CPU for rank '${r:-?}' (PIN_CPUS=$PIN_CPUS); running unpinned" >&2
  exec "$@"
fi
taskset -pc "${CPUS[$r]}" $$ >/dev/null
if [ -n "${PIN_LOG:-}" ]; then
  echo "rank $r pid $$ -> cpu $(taskset -cp $$ | sed 's/.*: //')" >> "$PIN_LOG"
fi
exec "$@"
