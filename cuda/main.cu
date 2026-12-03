// Versão CUDA: a geração inteira roda na GPU.
//
// - Matriz de distâncias, as duas populações, fitness e melhor rota ficam
//   residentes na GPU; só há cópia no início (população inicial + matriz) e
//   no fim (melhor rota).
// - Por geração, três kernels:
//     breed_kernel : elitismo + torneio + crossover OX + mutação (1 warp/filho)
//     eval_kernel  : custo das rotas (1 warp/indivíduo, redução por shuffle)
//     best_kernel  : argmin do fitness e atualização da melhor rota global
// - O RNG é o mesmo da versão sequencial (um sorteio por geração na CPU e um
//   estado derivado por filho), então o resultado é idêntico ao dela.

#include "../common/ga.h"
#include "../common/tsp.h"
#include <cuda_runtime.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err_ = (call);                                                 \
    if (err_ != cudaSuccess) {                                                 \
      fprintf(stderr, "Erro CUDA em %s:%d: %s\n", __FILE__, __LINE__,          \
              cudaGetErrorString(err_));                                       \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

#define FULL_MASK 0xffffffffu
#define WARP 32
#define EVAL_BLOCK 256
#define BEST_BLOCK 1024
#define MAX_SHARED_BYTES (48 * 1024)

static double get_time_sec(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// ---------------------------------------------------------------------------
// RNG e seleção no device: mesma lógica de common/ga.c
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t d_rand_u32(uint32_t *state) {
  uint32_t x = *state;
  if (x == 0)
    x = 2463534242U;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *state = x;
  return x;
}

__device__ __forceinline__ double d_rand_double(uint32_t *state) {
  return (double)d_rand_u32(state) / (double)UINT32_MAX;
}

__device__ __forceinline__ int d_rand_int(uint32_t *state, int min,
                                          int max_exclusive) {
  if (max_exclusive <= min)
    return min;
  return min + (int)(d_rand_u32(state) % (uint32_t)(max_exclusive - min));
}

__device__ __forceinline__ uint32_t d_child_seed(uint32_t base, int i) {
  uint32_t x = base + (uint32_t)i * 0x9E3779B9U;
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x ? x : 1U;
}

__device__ int d_select_tournament(const int *fitness, int pop, int k,
                                   uint32_t *rng) {
  int best_idx = d_rand_int(rng, 0, pop);
  int best_fit = fitness[best_idx];
  for (int i = 1; i < k; i++) {
    int candidate = d_rand_int(rng, 0, pop);
    if (fitness[candidate] < best_fit) {
      best_fit = fitness[candidate];
      best_idx = candidate;
    }
  }
  return best_idx;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// Um warp por filho. A lane 0 faz todos os sorteios (na mesma ordem da versão
// sequencial) e distribui as decisões; o trabalho O(n) é dividido entre as 32
// lanes. O OX vira uma compactação: os genes de parent2 fora do segmento são
// escritos na posição dada por um prefix-sum feito com __ballot_sync/__popc.
__global__ void breed_kernel(const int *__restrict__ cur_genes,
                             const int *__restrict__ cur_fitness,
                             int *__restrict__ next_genes,
                             const int *__restrict__ best_route,
                             const int *__restrict__ best_idx, int pop, int n,
                             int elite, int tournament_k, double crossover_rate,
                             double mutation_rate, uint32_t base) {
  extern __shared__ unsigned char smem[];
  int warp_in_block = threadIdx.x / WARP;
  int lane = threadIdx.x % WARP;
  int i = blockIdx.x * (blockDim.x / WARP) + warp_in_block;
  if (i >= pop)
    return; // o warp inteiro sai junto

  int *child = next_genes + (size_t)i * n;

  // Elitismo: posição 0 = melhor da geração atual, 1..elite-1 = melhor global
  if (i < elite) {
    const int *src =
        (i == 0) ? cur_genes + (size_t)(*best_idx) * n : best_route;
    for (int j = lane; j < n; j += WARP)
      child[j] = src[j];
    return;
  }

  int p1 = 0, p2 = 0, do_cx = 0, a = 0, b = 0, do_mut = 0, mi = 0, mj = 0;
  if (lane == 0) {
    uint32_t rng = d_child_seed(base, i);
    p1 = d_select_tournament(cur_fitness, pop, tournament_k, &rng);
    p2 = d_select_tournament(cur_fitness, pop, tournament_k, &rng);
    do_cx = d_rand_double(&rng) < crossover_rate;
    if (do_cx) {
      a = d_rand_int(&rng, 0, n);
      b = d_rand_int(&rng, 0, n);
      if (a > b) {
        int t = a;
        a = b;
        b = t;
      }
    }
    do_mut = d_rand_double(&rng) < mutation_rate;
    if (do_mut) {
      mi = d_rand_int(&rng, 0, n);
      mj = d_rand_int(&rng, 0, n);
      if (mi > mj) {
        int t = mi;
        mi = mj;
        mj = t;
      }
    }
  }
  p1 = __shfl_sync(FULL_MASK, p1, 0);
  p2 = __shfl_sync(FULL_MASK, p2, 0);
  do_cx = __shfl_sync(FULL_MASK, do_cx, 0);
  a = __shfl_sync(FULL_MASK, a, 0);
  b = __shfl_sync(FULL_MASK, b, 0);
  do_mut = __shfl_sync(FULL_MASK, do_mut, 0);
  mi = __shfl_sync(FULL_MASK, mi, 0);
  mj = __shfl_sync(FULL_MASK, mj, 0);

  const int *par1 = cur_genes + (size_t)p1 * n;
  const int *par2 = cur_genes + (size_t)p2 * n;

  if (do_cx) {
    unsigned char *used = smem + (size_t)warp_in_block * n;
    for (int j = lane; j < n; j += WARP)
      used[j] = 0;
    __syncwarp();

    // Copia o segmento [a, b] do parent1
    for (int j = a + lane; j <= b; j += WARP) {
      int g = par1[j];
      child[j] = g;
      used[g] = 1;
    }
    __syncwarp();

    // Preenche o resto na ordem de parent2, a partir de b+1
    int count = 0;
    for (int k0 = 0; k0 < n; k0 += WARP) {
      int k = k0 + lane;
      int gene = 0;
      bool take = false;
      if (k < n) {
        gene = par2[(b + 1 + k) % n];
        take = !used[gene];
      }
      unsigned mask = __ballot_sync(FULL_MASK, take);
      if (take) {
        int off = count + __popc(mask & ((1u << lane) - 1u));
        child[(b + 1 + off) % n] = gene;
      }
      count += __popc(mask);
    }
  } else {
    for (int j = lane; j < n; j += WARP)
      child[j] = par1[j];
  }
  __syncwarp();

  // Mutação por inversão do trecho [mi, mj]
  if (do_mut) {
    int swaps = (mj - mi + 1) / 2;
    for (int t = lane; t < swaps; t += WARP) {
      int x = child[mi + t];
      child[mi + t] = child[mj - t];
      child[mj - t] = x;
    }
  }
}

// Um warp por indivíduo: as lanes leem genes vizinhos (acesso coalescido) e
// somam as arestas; a soma do warp sai por __shfl_down_sync.
__global__ void eval_kernel(const int *__restrict__ genes,
                            int *__restrict__ fitness,
                            const int *__restrict__ dist, int pop, int n) {
  int w = (blockIdx.x * blockDim.x + threadIdx.x) / WARP;
  int lane = threadIdx.x % WARP;
  if (w >= pop)
    return;

  const int *route = genes + (size_t)w * n;
  int sum = 0;
  for (int j = lane; j < n; j += WARP) {
    int u = route[j];
    int v = route[(j + 1 == n) ? 0 : j + 1];
    sum += dist[(size_t)u * n + v];
  }
  for (int off = WARP / 2; off > 0; off /= 2)
    sum += __shfl_down_sync(FULL_MASK, sum, off);
  if (lane == 0)
    fitness[w] = sum;
}

// Um único bloco: argmin do fitness (empate -> menor índice, como na versão
// sequencial) e, se melhorou, copia a rota para a melhor global.
__global__ void best_kernel(const int *__restrict__ genes,
                            const int *__restrict__ fitness, int pop, int n,
                            int *best_idx, int *best_fitness,
                            int *__restrict__ best_route) {
  __shared__ int s_fit[BEST_BLOCK];
  __shared__ int s_idx[BEST_BLOCK];
  __shared__ int s_improved;
  int tid = threadIdx.x;

  int f = INT_MAX, idx = INT_MAX;
  for (int i = tid; i < pop; i += blockDim.x) {
    if (fitness[i] < f) {
      f = fitness[i];
      idx = i;
    }
  }
  s_fit[tid] = f;
  s_idx[tid] = idx;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s /= 2) {
    if (tid < s) {
      int of = s_fit[tid + s], oi = s_idx[tid + s];
      if (of < s_fit[tid] || (of == s_fit[tid] && oi < s_idx[tid])) {
        s_fit[tid] = of;
        s_idx[tid] = oi;
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    *best_idx = s_idx[0];
    s_improved = s_fit[0] < *best_fitness;
    if (s_improved)
      *best_fitness = s_fit[0];
  }
  __syncthreads();

  if (s_improved) {
    const int *src = genes + (size_t)s_idx[0] * n;
    for (int j = tid; j < n; j += blockDim.x)
      best_route[j] = src[j];
  }
}

// ---------------------------------------------------------------------------

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "Uso: %s <arquivo.tsp> [pop_size] [generations] [seed]\n",
            argv[0]);
    return 1;
  }

  const char *filepath = argv[1];
  GAParams params = {(argc > 2) ? atoi(argv[2]) : 512,
                     (argc > 3) ? atoi(argv[3]) : 1000,
                     4,
                     0.85,
                     0.15,
                     1,
                     (argc > 4) ? (uint32_t)atoi(argv[4]) : 42U};

  TSPInstance *tsp = tsp_load(filepath);
  if (!tsp)
    return 1;
  int n = tsp->dimension;
  int p = params.pop_size;

  // O buffer `used` do OX fica em memória compartilhada (n bytes por warp)
  if (n > MAX_SHARED_BYTES) {
    fprintf(stderr, "Erro: instancia com %d cidades excede o limite de %d\n",
            n, MAX_SHARED_BYTES);
    return 1;
  }
  int breed_warps = MAX_SHARED_BYTES / n;
  if (breed_warps > 8)
    breed_warps = 8;
  size_t breed_smem = (size_t)breed_warps * n;
  int breed_grid = (p + breed_warps - 1) / breed_warps;
  int eval_grid = (int)(((size_t)p * WARP + EVAL_BLOCK - 1) / EVAL_BLOCK);

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  CUDA_CHECK(cudaFree(0)); // inicializa o contexto fora da medição

  size_t dist_bytes = (size_t)n * n * sizeof(int);
  size_t genes_bytes = (size_t)p * n * sizeof(int);
  int *d_dist, *d_genes[2], *d_fitness[2], *d_best_route, *d_best_idx,
      *d_best_fitness;
  CUDA_CHECK(cudaMalloc(&d_dist, dist_bytes));
  for (int k = 0; k < 2; k++) {
    CUDA_CHECK(cudaMalloc(&d_genes[k], genes_bytes));
    CUDA_CHECK(cudaMalloc(&d_fitness[k], (size_t)p * sizeof(int)));
  }
  CUDA_CHECK(cudaMalloc(&d_best_route, (size_t)n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_best_idx, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_best_fitness, sizeof(int)));

  cudaEvent_t ev_start, ev_stop;
  CUDA_CHECK(cudaEventCreate(&ev_start));
  CUDA_CHECK(cudaEventCreate(&ev_stop));

  Population *pop = ga_pop_create(p, n);
  uint32_t rng = params.seed;
  double t_start = get_time_sec();

  // População inicial na CPU (mesma da versão sequencial) e envio único
  ga_pop_init(pop, params.seed);
  double t0 = get_time_sec();
  int int_max = INT_MAX;
  CUDA_CHECK(cudaMemcpy(d_dist, tsp->dist_matrix, dist_bytes,
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_genes[0], pop->genes, genes_bytes,
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_best_fitness, &int_max, sizeof(int),
                        cudaMemcpyHostToDevice));
  double transfer = get_time_sec() - t0;

  int cur = 0;
  CUDA_CHECK(cudaEventRecord(ev_start));
  eval_kernel<<<eval_grid, EVAL_BLOCK>>>(d_genes[cur], d_fitness[cur], d_dist,
                                         p, n);
  best_kernel<<<1, BEST_BLOCK>>>(d_genes[cur], d_fitness[cur], p, n,
                                 d_best_idx, d_best_fitness, d_best_route);

  for (int gen = 0; gen < params.generations; gen++) {
    int nxt = 1 - cur;
    uint32_t base = ga_rand_u32(&rng);
    breed_kernel<<<breed_grid, breed_warps * WARP, breed_smem>>>(
        d_genes[cur], d_fitness[cur], d_genes[nxt], d_best_route, d_best_idx,
        p, n, params.elitism_count, params.tournament_k,
        params.crossover_rate, params.mutation_rate, base);
    cur = nxt;
    eval_kernel<<<eval_grid, EVAL_BLOCK>>>(d_genes[cur], d_fitness[cur],
                                           d_dist, p, n);
    best_kernel<<<1, BEST_BLOCK>>>(d_genes[cur], d_fitness[cur], p, n,
                                   d_best_idx, d_best_fitness, d_best_route);
  }
  CUDA_CHECK(cudaEventRecord(ev_stop));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventSynchronize(ev_stop));

  int best_cost;
  t0 = get_time_sec();
  CUDA_CHECK(cudaMemcpy(&best_cost, d_best_fitness, sizeof(int),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(pop->best_route, d_best_route, (size_t)n * sizeof(int),
                        cudaMemcpyDeviceToHost));
  transfer += get_time_sec() - t0;
  double total = get_time_sec() - t_start;

  float kernel_ms;
  CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, ev_start, ev_stop));

  // Conferência (fora da medição): a melhor rota é uma permutação válida e o
  // custo dela bate com o calculado na GPU
  unsigned char *seen = (unsigned char *)calloc((size_t)n, 1);
  int valid = 1;
  for (int j = 0; j < n && valid; j++) {
    int g = pop->best_route[j];
    if (g < 0 || g >= n || seen[g])
      valid = 0;
    else
      seen[g] = 1;
  }
  free(seen);
  if (!valid ||
      tsp_route_cost(pop->best_route, n, tsp->dist_matrix) != best_cost) {
    fprintf(stderr, "Erro: melhor rota retornada pela GPU e invalida\n");
    return 1;
  }

  printf("instance=%s,cities=%d,pop=%d,gens=%d,seed=%u,device=%s,"
         "best_cost=%d,time_sec=%.6f,kernel_sec=%.6f,transfer_sec=%.6f\n",
         tsp->name, n, p, params.generations, params.seed, prop.name,
         best_cost, total, kernel_ms / 1000.0, transfer);

  cudaEventDestroy(ev_start);
  cudaEventDestroy(ev_stop);
  cudaFree(d_dist);
  for (int k = 0; k < 2; k++) {
    cudaFree(d_genes[k]);
    cudaFree(d_fitness[k]);
  }
  cudaFree(d_best_route);
  cudaFree(d_best_idx);
  cudaFree(d_best_fitness);
  ga_pop_free(pop);
  tsp_free(tsp);
  return 0;
}
