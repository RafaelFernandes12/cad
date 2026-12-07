#!/bin/bash

#SBATCH --job-name=TSP_cpu_extra
#SBATCH --output=saida%j.out
#SBATCH --error=erro%j.err
#SBATCH --partition=amd-512
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=4
#SBATCH --exclusive
#SBATCH --time=0-2:30

# Rode a partir da raiz do repositório:  sbatch scripts/job_cpu_extra.sbatch
# 1) instância grande (rl5915): sequencial + escalabilidade forte e fraca
# 2) varredura do tamanho da população (seq e MPI+OpenMP 8p x 4t)
# Grava em results/raw_cpu_extra.log (não mexe no raw.log existente).
cd "$SLURM_SUBMIT_DIR"
mpirun --version | head -1

bash scripts/build.sh
export SKIP_GPU=1   # nó de CPU: não testa as versões de GPU
bash scripts/smoke_test.sh || { echo "Smoke test falhou; abortando."; exit 1; }

export OUT=results/raw_cpu_extra.log
export GENS=1000 POP=512 PROCS="1 2 4 8" THREADS="1 2 4"

INSTANCES=rl5915 SEEDS="1 2 3" bash scripts/run_experiments.sh seq mpi_strong mpi_weak

INSTANCES="berlin52 pr1002 rl5915" SEEDS="1 2 3" POPS="128 256 512 1024 2048" \
  POPSIZE_PROCS=8 POPSIZE_THREADS=4 bash scripts/run_experiments.sh popsize_cpu
