# Sem CUDA Toolkit instalado, compile dentro do container oficial (a partir
# da raiz do repositório):
#   podman run --rm --security-opt label=disable -v "$PWD":/src -w /src \
#     docker.io/nvidia/cuda:13.0.1-devel-ubuntu24.04 make -C cuda
# O binário roda direto no host (cudart estático; só precisa do driver).
NVCC = nvcc
# GTX 1650 = sm_75; também gera código para Ampere/Ada e PTX para GPUs novas
ARCH = -gencode arch=compute_75,code=sm_75 \
       -gencode arch=compute_80,code=sm_80 \
       -gencode arch=compute_86,code=sm_86 \
       -gencode arch=compute_89,code=[sm_89,compute_89]
CFLAGS = -O3 $(ARCH) -Xcompiler -Wall -I../common
LDFLAGS = -lm

SRCS = main.cu ../common/tsp.c ../common/ga.c
TARGET = tsp_cuda

all: $(TARGET)

$(TARGET): $(SRCS)
	$(NVCC) $(CFLAGS) -o $(TARGET) $(SRCS) $(LDFLAGS)

.PHONY: all clean

clean:
	rm -f $(TARGET)
