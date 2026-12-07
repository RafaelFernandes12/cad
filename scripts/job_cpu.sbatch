#!/bin/bash

#SBATCH --job-name=TSP_cpu
#SBATCH --output=saida%j.out
#SBATCH --error=erro%j.err
#SBATCH --partition=amd-512
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=4
#SBATCH --exclusive
#SBATCH --time=0-4:00

# Rode a partir da raiz do repositório:  sbatch scripts/job_cpu.sbatch
# Ocupa 1 nó: até 8 processos MPI x 4 threads OpenMP. Se o cluster recusar
# --exclusive, remova essa linha.
# Se `mpirun --version` NÃO for OpenMPI, rode antes: export MPIRUN_FLAGS=""

cd "$SLURM_SUBMIT_DIR"
mpirun --version | head -1

bash scripts/build.sh
export SKIP_GPU=1   # nó de CPU: não testa as versões de GPU
bash scripts/smoke_test.sh || { echo "Smoke test falhou; abortando."; exit 1; }

export INSTANCES="${INSTANCES:-berlin52 pr1002}"   # inclua rl5915 depois de medir o tempo
export SEEDS="1 2 3 4 5" GENS=1000 POP=512
export PROCS="1 2 4 8" THREADS="1 2 4"
bash scripts/run_experiments.sh seq mpi_strong mpi_weak
