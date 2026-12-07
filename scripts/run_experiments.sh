#!/usr/bin/env bash
# Roda os experimentos e acumula cada saída em results/raw.log, no formato:
#   exp=<experimento>,version=<versao>,<saída do programa>
#
# Uso:  scripts/run_experiments.sh <experimento> [<experimento> ...]
#   experimentos: seq | mpi_strong | mpi_weak | gpu | seq_gpunode | popsize_cpu | popsize_gpu | all
#
# Tudo é configurável por variável de ambiente, por exemplo:
#   INSTANCES="berlin52 pr1002" SEEDS="1 2 3" PROCS="1 2 4" THREADS="1 2 4" \
#     scripts/run_experiments.sh mpi_strong
#
# As sementes fazem o papel de repetições (as mesmas em todas as versões).

set -u
: "${MPIRUN_FLAGS=--bind-to none}"   # flags do mpirun (vazio se não for OpenMPI)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/data"
OUT="${OUT:-$ROOT/results/raw.log}"   # use OUT=... para separar jobs simultâneos
mkdir -p "$ROOT/results"

INSTANCES="${INSTANCES:-berlin52 pr1002 rl5915}"
SEEDS="${SEEDS:-1 2 3 4 5}"
POP="${POP:-512}"                 # população total (strong) / de referência
GENS="${GENS:-1000}"
PROCS="${PROCS:-1 2 4}"           # processos MPI (ilhas)
THREADS="${THREADS:-1 2 4}"       # threads OpenMP por processo
POP_PER_ISLAND="${POP_PER_ISLAND:-128}"   # escalabilidade fraca
POPS="${POPS:-128 256 512 1024 2048}"     # varredura de tamanho da população
MIG_INTERVAL="${MIG_INTERVAL:-50}"
MIGRANTS="${MIGRANTS:-2}"

SEQ_BIN="$ROOT/seq/main"
MPI_BIN="$ROOT/mpi_omp/tsp_mpi_omp"
OMPGPU_BIN="$ROOT/omp_gpu/tsp_omp_gpu"
CUDA_BIN="$ROOT/cuda/tsp_cuda"

# log <experimento> <versao> <comando...>: roda e registra a linha de saída
log() {
  local exp="$1" ver="$2"; shift 2
  local line
  if line="$("$@" 2>/dev/null | grep '^instance=')" && [ -n "$line" ]; then
    echo "exp=$exp,version=$ver,$line" | tee -a "$OUT"
  else
    echo "FALHOU: exp=$exp version=$ver cmd=$*" >&2
  fi
}

have() { [ -x "$1" ] || { echo "Aviso: $1 nao encontrado, pulando" >&2; return 1; }; }

exp_seq() {
  have "$SEQ_BIN" || return
  for inst in $INSTANCES; do for s in $SEEDS; do
    log seq seq "$SEQ_BIN" "$DATA/$inst.tsp" "$POP" "$GENS" "$s"
  done; done
}

# Escalabilidade forte: população total fixa, varia processos x threads
exp_mpi_strong() {
  have "$MPI_BIN" || return
  for inst in $INSTANCES; do for p in $PROCS; do for t in $THREADS; do for s in $SEEDS; do
    OMP_NUM_THREADS=$t log mpi_strong mpi_omp \
      mpirun $MPIRUN_FLAGS -np "$p" "$MPI_BIN" "$DATA/$inst.tsp" \
      "$POP" "$GENS" "$s" "$MIG_INTERVAL" "$MIGRANTS"
  done; done; done; done
}

# Escalabilidade fraca: população por ilha fixa (pop_total = p * POP_PER_ISLAND)
exp_mpi_weak() {
  have "$MPI_BIN" || return
  for inst in $INSTANCES; do for p in $PROCS; do for s in $SEEDS; do
    OMP_NUM_THREADS=1 log mpi_weak mpi_omp \
      mpirun $MPIRUN_FLAGS -np "$p" "$MPI_BIN" "$DATA/$inst.tsp" \
      "$((p * POP_PER_ISLAND))" "$GENS" "$s" "$MIG_INTERVAL" "$MIGRANTS"
  done; done; done
}

exp_gpu() {
  for inst in $INSTANCES; do for s in $SEEDS; do
    if have "$OMPGPU_BIN"; then
      OMP_TARGET_OFFLOAD=MANDATORY log gpu omp_gpu \
        "$OMPGPU_BIN" "$DATA/$inst.tsp" "$POP" "$GENS" "$s"
    fi
    if have "$CUDA_BIN"; then
      log gpu cuda "$CUDA_BIN" "$DATA/$inst.tsp" "$POP" "$GENS" "$s"
    fi
  done; done
}

# Sequencial medido no MESMO nó da GPU (baseline justo para omp_gpu e cuda)
exp_seq_gpunode() {
  have "$SEQ_BIN" || return
  for inst in $INSTANCES; do for s in $SEEDS; do
    log seq_gpunode seq_gpunode "$SEQ_BIN" "$DATA/$inst.tsp" "$POP" "$GENS" "$s"
  done; done
}

# Varredura do tamanho da população, versões de CPU (rode num nó de CPU)
exp_popsize_cpu() {
  for inst in $INSTANCES; do for pop in $POPS; do for s in $SEEDS; do
    have "$SEQ_BIN" && log popsize_cpu seq "$SEQ_BIN" "$DATA/$inst.tsp" "$pop" "$GENS" "$s"
    if [ -x "$MPI_BIN" ]; then
      OMP_NUM_THREADS="${POPSIZE_THREADS:-4}" log popsize_cpu mpi_omp \
        mpirun $MPIRUN_FLAGS -np "${POPSIZE_PROCS:-1}" "$MPI_BIN" "$DATA/$inst.tsp" \
        "$pop" "$GENS" "$s" "$MIG_INTERVAL" "$MIGRANTS"
    fi
  done; done; done
}

# Varredura do tamanho da população, versões de GPU + sequencial no nó da GPU
exp_popsize_gpu() {
  for inst in $INSTANCES; do for pop in $POPS; do for s in $SEEDS; do
    have "$SEQ_BIN" && log popsize_gpu seq_gpunode "$SEQ_BIN" "$DATA/$inst.tsp" "$pop" "$GENS" "$s"
    [ -x "$OMPGPU_BIN" ] && OMP_TARGET_OFFLOAD=MANDATORY log popsize_gpu omp_gpu \
      "$OMPGPU_BIN" "$DATA/$inst.tsp" "$pop" "$GENS" "$s"
    [ -x "$CUDA_BIN" ] && log popsize_gpu cuda "$CUDA_BIN" "$DATA/$inst.tsp" "$pop" "$GENS" "$s"
  done; done; done
}

[ $# -eq 0 ] && { sed -n '2,13p' "$0"; exit 1; }
for e in "$@"; do
  case "$e" in
    seq) exp_seq ;;
    mpi_strong) exp_mpi_strong ;;
    mpi_weak) exp_mpi_weak ;;
    gpu) exp_gpu ;;
    seq_gpunode) exp_seq_gpunode ;;
    popsize_cpu) exp_popsize_cpu ;;
    popsize_gpu) exp_popsize_gpu ;;
    all) exp_seq; exp_mpi_strong; exp_mpi_weak; exp_gpu; exp_seq_gpunode; exp_popsize_cpu; exp_popsize_gpu ;;
    *) echo "experimento desconhecido: $e" >&2; exit 1 ;;
  esac
done
