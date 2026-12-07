#!/bin/bash

#SBATCH --job-name=TSP_gpu_extra
#SBATCH --output=saida%j.out
#SBATCH --error=erro%j.err
#SBATCH --partition=gpu-4-a100
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --time=0-2:00

# Rode a partir da raiz do repositório:
#   sbatch scripts/job_gpu_extra.sbatch                         (A100)
#   sbatch --partition=gpu-8-v100 scripts/job_gpu_extra.sbatch   (V100)
cd "$SLURM_SUBMIT_DIR"

# --- CUDA: tenta os módulos do NPAD em ordem até o nvcc aparecer ------------
for m in "compilers/nvidia/cuda/12.6" \
         "softwares/tau/2.34 cuda/12.6.2-gcc-8.5.0-ccowvbs" \
         "softwares/tau/2.34 cuda/12.6.2-gcc-8.5.0-ehvl44c"; do
  module load $m 2>/dev/null
  if command -v nvcc >/dev/null; then echo "CUDA via: $m"; break; fi
  module unload $m 2>/dev/null
done
command -v nvcc >/dev/null || echo "AVISO: nvcc nao encontrado; a versao CUDA nao sera compilada"

nvidia-smi --query-gpu=name,compute_cap --format=csv
# Arquitetura detectada automaticamente (A100 = 8.0 -> sm_80, V100 = 7.0 -> sm_70)
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
[ -n "$cap" ] && export CUDA_ARCH="-gencode arch=compute_${cap},code=sm_${cap}"
echo "CUDA_ARCH=$CUDA_ARCH"

# 1ª compilação: seq, mpi_omp, cuda e (se o gcc tiver offload) omp_gpu
bash scripts/build.sh

# --- OpenMP em GPU: se o gcc não gerou o binário, tenta o nvc (NVHPC) -------
if [ ! -x omp_gpu/tsp_omp_gpu ]; then
  module load softwares/tau/2.34 nvhpc/24.9-gcc-12.3.0-gmnhzen 2>/dev/null
  if command -v nvc >/dev/null; then
    echo "OpenMP GPU via nvc"
    export OMPGPU_CC=nvc NVC_GPU_FLAGS="-gpu=cc${cap}"
    make -C omp_gpu clean >/dev/null 2>&1
    bash scripts/build.sh
  else
    echo "AVISO: nem gcc offload nem nvc disponiveis; omp_gpu fica de fora"
  fi
fi

if [ ! -x cuda/tsp_cuda ] && [ ! -x omp_gpu/tsp_omp_gpu ]; then
  echo "Nenhuma versao de GPU compilou; abortando (veja erro*.err)."; exit 1
fi
export SKIP_MPI=1   # o job de GPU não usa MPI
bash scripts/smoke_test.sh || { echo "Smoke test falhou; abortando."; exit 1; }

# Grava em results/raw_gpu_extra.log (não mexe no raw.log existente).
export OUT=results/raw_gpu_extra.log
export GENS=1000 POP=512

# Sequencial no MESMO nó da GPU (baseline justo): berlin52 e pr1002 (mesma config do exp gpu)
INSTANCES="berlin52 pr1002" SEEDS="1 2 3 4 5" bash scripts/run_experiments.sh seq_gpunode
# Instância grande: sequencial deste nó + versões de GPU
INSTANCES=rl5915 SEEDS="1 2 3" bash scripts/run_experiments.sh seq_gpunode gpu
# Varredura do tamanho da população (omp_gpu, cuda e seq deste nó)
INSTANCES="berlin52 pr1002 rl5915" SEEDS="1 2 3" POPS="128 256 512 1024 2048" \
  bash scripts/run_experiments.sh popsize_gpu
