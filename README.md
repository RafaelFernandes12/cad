# TSP com Algoritmo Genético: Implementação e Análise de Desempenho

Projeto da 3ª unidade da disciplina **IMD1116 – Computação de Alto Desempenho** (UFRN, Profa. Carla Santana).

O objetivo é implementar um problema do tipo **BSP (Bulk Synchronous Parallel)** em diferentes modelos de programação paralela e comparar o desempenho entre as versões sequencial, CPU e GPU.

## Integrantes

| Integrante | Responsabilidade |
|---|---|
| Tobias Nogueira Lopes | Núcleo comum (leitura TSPLIB, rotas, distâncias, operadores do GA) |
| Rafael Fernandes da Silva | Versões do programa (sequencial, MPI + OpenMP, OpenMP GPU, CUDA) |
| Vinicius Dantas Rodrigues | Experimentos e análise de desempenho |

## Problema

**Problema do Caixeiro Viajante (TSP)**, resolvido com **Algoritmo Genético**: encontrar a rota de menor distância total que visita todas as cidades exatamente uma vez e retorna à origem.

**Dados:** instâncias de benchmark do [TSPLIB](http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/) (formato `EUC_2D`), que trazem o custo ótimo conhecido para comparação.

### Por que é um problema BSP

Cada geração do GA é um superpasso: as avaliações dos indivíduos são independentes (processamento local), seguidas de uma sincronização (seleção global/migração) antes da próxima iteração.

## Algoritmo genético

- Representação por **permutação** de cidades
- Seleção por **torneio**
- Crossover **OX** (Order Crossover)
- Mutação por **swap** ou **inversão**
- **Elitismo**
- Mesmos parâmetros e mesmas sementes em todas as versões, para comparação justa

## Versões

| Versão | Descrição |
|---|---|
| Sequencial | Baseline para o cálculo de speedup |
| MPI + OpenMP | Modelo de **ilhas**: cada processo MPI executa uma população independente, com **migração** periódica dos melhores indivíduos entre ilhas. Dentro de cada ilha, a avaliação de fitness é paralelizada com threads OpenMP |
| OpenMP em GPU | Avaliação de fitness com `target teams distribute parallel for`, mantendo os dados na GPU para reduzir transferências |
| CUDA | Kernel de avaliação de fitness (e, se possível, operadores genéticos) na GPU |

## Estrutura do repositório

> Ajuste os nomes das pastas conforme a estrutura real do repositório.

```
cad/
├── common/      # núcleo: leitor TSPLIB, distâncias, operadores do GA
├── seq/         # versão sequencial
├── mpi_omp/     # versão MPI + OpenMP
├── omp_gpu/     # versão OpenMP em GPU
├── cuda/        # versão CUDA
├── data/        # instâncias TSPLIB (.tsp)
├── scripts/     # scripts de execução dos experimentos
└── results/     # saídas dos experimentos (CSV) e gráficos
```

## Requisitos

- Compilador C/C++ (gcc/g++)
- MPI (OpenMPI ou MPICH)
- OpenMP (incluso no gcc)
- Para as versões em GPU: GPU NVIDIA, CUDA Toolkit e compilador com suporte a offload OpenMP (por exemplo `gcc` com `gcc-offload-nvptx`, ou `nvc`)

## Compilação e execução

> Os comandos abaixo são um modelo. Substitua pelos reais assim que os Makefiles estiverem prontos.

```bash
# Sequencial
make -C seq
./seq/main data/berlin52.tsp [pop_size] [generations] [seed]

# MPI + OpenMP (4 processos, 4 threads por processo)
# pop_total é dividida entre as ilhas; migração em anel a cada
# migration_interval gerações (padrão 50), trocando num_migrants (padrão 2)
make -C mpi_omp
OMP_NUM_THREADS=4 mpirun --bind-to none -np 4 ./mpi_omp/tsp_mpi_omp \
    data/berlin52.tsp [pop_total] [generations] [seed] [migration_interval] [num_migrants]

# OpenMP em GPU
# OMP_TARGET_OFFLOAD=MANDATORY faz falhar em vez de cair na CPU se não houver GPU
make -C omp_gpu
OMP_TARGET_OFFLOAD=MANDATORY ./omp_gpu/tsp_omp_gpu data/berlin52.tsp [pop_size] [generations] [seed]

# CUDA
# Sem CUDA Toolkit no host, compile no container oficial (o binário roda no host):
#   podman run --rm --security-opt label=disable -v "$PWD":/src -w /src \
#     docker.io/nvidia/cuda:13.0.1-devel-ubuntu24.04 make -C cuda
make -C cuda
./cuda/tsp_cuda data/berlin52.tsp [pop_size] [generations] [seed]
```

## Experimentos

**Variações:**
- Instâncias de tamanhos diferentes (por exemplo `berlin52`, `kroA100`, `ch150`, `a280`, `pr1002`)
- Número de processos MPI e de threads OpenMP
- Tamanho da população

**Métricas:**
- Tempo de execução, speedup e eficiência
- Escalabilidade **forte** (população total fixa) e **fraca** (população por ilha fixa)
- Qualidade da solução (distância em relação ao ótimo conhecido do TSPLIB)
- Overhead de comunicação no MPI e balanceamento de carga
- Tempo de transferência CPU ↔ GPU
- Comparação entre OpenMP-GPU e CUDA

Cada configuração deve ser executada várias vezes, e os resultados consolidados em `results/`.

## Status

- [X] Estrutura do projeto
- [X] Leitor de instâncias TSPLIB
- [X] Cálculo de distâncias e operadores do GA
- [X] Versão sequencial
- [X] Versão MPI + OpenMP
- [X] Versão OpenMP em GPU
- [X] Versão CUDA
- [X] Experimentos e análise de resultados
