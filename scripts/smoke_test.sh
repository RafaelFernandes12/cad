#!/usr/bin/env bash
# Teste de correção: com mesma instância/pop/gens/semente, todas as versões
# devem dar o MESMO best_cost do sequencial (MPI só com 1 processo).
# Se OFFLOAD_MODE=DEFAULT, o omp_gpu pode cair na CPU (útil só para depurar).
cd "$(dirname "$0")/.." || exit 1
: "${MPIRUN_FLAGS=--bind-to none}"
INST="${INST:-berlin52}"; POP="${POP:-512}"; GENS="${GENS:-1000}"; SEED="${SEED:-1}"
F="data/$INST.tsp"
field() { sed -n "s/.*$1=\([^,]*\).*/\1/p"; }

[ -x seq/main ] || { echo "seq/main nao existe (rode scripts/build.sh)"; exit 1; }
ref=$(seq/main "$F" "$POP" "$GENS" "$SEED" | field best_cost)
echo "referencia (seq): best_cost=$ref"
fail=0

check() {  # check <rótulo> <comando...>
  local label="$1"; shift
  local out cost dev errf
  errf=$(mktemp)
  out=$("$@" 2>"$errf" | grep '^instance=')
  cost=$(echo "$out" | field best_cost); dev=$(echo "$out" | field device)
  if [ "$cost" = "$ref" ]; then echo "PASS  $label (best_cost=$cost ${dev:+device=$dev})"
  else echo "FAIL  $label (best_cost='$cost', esperado $ref)"
       echo "      motivo: $(grep -v '^$' "$errf" | head -2 | tr '\n' ' ')"; fail=1; fi
  rm -f "$errf"
}

# SKIP_GPU=1 pula os testes de GPU (usado nos jobs de CPU: os binários de GPU
# podem existir na pasta, mas não rodam em nó sem GPU)
# SKIP_MPI=1 pula os testes de MPI (usado no job de GPU, onde os módulos do NVHPC
# podem trocar o mpirun)
[ "${SKIP_MPI:-0}" != 1 ] && [ -x mpi_omp/tsp_mpi_omp ] && {
  OMP_NUM_THREADS=1 check "mpi_omp np=1 threads=1" mpirun $MPIRUN_FLAGS -np 1 mpi_omp/tsp_mpi_omp "$F" "$POP" "$GENS" "$SEED"
  OMP_NUM_THREADS=4 check "mpi_omp np=1 threads=4" mpirun $MPIRUN_FLAGS -np 1 mpi_omp/tsp_mpi_omp "$F" "$POP" "$GENS" "$SEED"
}
[ "${SKIP_GPU:-0}" != 1 ] && [ -x omp_gpu/tsp_omp_gpu ] && OMP_TARGET_OFFLOAD="${OFFLOAD_MODE:-MANDATORY}" \
  check "omp_gpu" omp_gpu/tsp_omp_gpu "$F" "$POP" "$GENS" "$SEED"
[ "${SKIP_GPU:-0}" != 1 ] && [ -x cuda/tsp_cuda ] && check "cuda" cuda/tsp_cuda "$F" "$POP" "$GENS" "$SEED"

[ $fail -eq 0 ] && echo "Tudo certo." || echo "ATENCAO: ha divergencias."
exit $fail
