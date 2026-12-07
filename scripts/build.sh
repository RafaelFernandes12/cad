#!/usr/bin/env bash
# Compila as versões disponíveis no ambiente atual (rode DENTRO do cluster,
# depois de carregar os módulos). Variáveis opcionais:
#   CUDA_ARCH="-gencode arch=compute_80,code=sm_80"   (troque conforme a GPU)
#   OMPGPU_CC=nvc                                      (usa nvc -mp=gpu em vez de gcc)
cd "$(dirname "$0")/.." || exit 1

echo "== seq";    make -C seq || echo "FALHOU: seq"

if command -v mpicc >/dev/null; then echo "== mpi_omp"; make -C mpi_omp || echo "FALHOU: mpi_omp"
else echo "Aviso: mpicc nao encontrado (module load do OpenMPI?)"; fi

if [ "${OMPGPU_CC:-}" = "nvc" ]; then
  echo "== omp_gpu (nvc)"
  make -C omp_gpu CC=nvc CFLAGS="-O3 -mp=gpu ${NVC_GPU_FLAGS:-} -I../common" \
    LDFLAGS="-lm -mp=gpu ${NVC_GPU_FLAGS:-}" || echo "FALHOU: omp_gpu"
else
  echo "== omp_gpu (gcc offload)"; make -C omp_gpu || echo "FALHOU: omp_gpu"
fi

if command -v nvcc >/dev/null; then
  echo "== cuda"
  if [ -n "${CUDA_ARCH:-}" ]; then make -C cuda ARCH="$CUDA_ARCH" || echo "FALHOU: cuda"
  else make -C cuda || echo "FALHOU: cuda"; fi
else echo "Aviso: nvcc nao encontrado (module load do CUDA?)"; fi
