// Versão OpenMP em GPU: avaliação de fitness na GPU via offload OpenMP.
//
// - A matriz de distâncias vai para a GPU uma única vez e fica lá até o fim.
// - Os buffers de genes e fitness das duas populações (atual e próxima) são
//   alocados na GPU uma vez (target enter data); a cada geração só trafegam
//   os genes novos (CPU -> GPU) e o vetor de fitness (GPU -> CPU).
// - Os operadores genéticos (torneio, OX, mutação) rodam na CPU, com o mesmo
//   código da versão sequencial, então o resultado é idêntico ao dela.
//
// A saída separa o tempo de kernel, de transferência e de CPU.

#include "../common/ga.h"
#include "../common/tsp.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double get_time_sec(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct {
  double kernel;   // tempo dos kernels de avaliação
  double transfer; // tempo de cópias CPU <-> GPU
} GpuTimes;

// Avalia a população na GPU. `genes`, `fitness` e `dist` já estão mapeados.
// Uma thread por indivíduo, que percorre a rota inteira. (Testamos também um
// time por indivíduo com redução sobre as arestas: ficou mais lento com o gcc,
// pois o custo é dominado pelos acessos aleatórios à matriz de distâncias.)
static void gpu_evaluate_population(Population *pop, const int *dist,
                                    GpuTimes *t) {
  int n = pop->num_cities;
  int p = pop->pop_size;
  int *genes = pop->genes;
  int *fitness = pop->fitness;

  double t0 = get_time_sec();
#pragma omp target update to(genes[0 : (size_t)p * n])
  double t1 = get_time_sec();

#pragma omp target teams distribute parallel for
  for (int i = 0; i < p; i++) {
    const int *route = &genes[(size_t)i * n];
    int total = 0;
    for (int j = 0; j < n; j++) {
      int u = route[j];
      int v = route[(j + 1 == n) ? 0 : j + 1];
      total += dist[(size_t)u * n + v];
    }
    fitness[i] = total;
  }
  double t2 = get_time_sec();

#pragma omp target update from(fitness[0 : p])
  double t3 = get_time_sec();

  t->transfer += (t1 - t0) + (t3 - t2);
  t->kernel += t2 - t1;
}

static void gpu_map_population(Population *pop) {
  size_t len = (size_t)pop->pop_size * pop->num_cities;
  int *genes = pop->genes;
  int *fitness = pop->fitness;
  int p = pop->pop_size;
#pragma omp target enter data map(alloc : genes[0 : len], fitness[0 : p])
}

static void gpu_unmap_population(Population *pop) {
  size_t len = (size_t)pop->pop_size * pop->num_cities;
  int *genes = pop->genes;
  int *fitness = pop->fitness;
  int p = pop->pop_size;
#pragma omp target exit data map(delete : genes[0 : len], fitness[0 : p])
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "Uso: %s <arquivo.tsp> [pop_size] [generations] [seed]\n",
            argv[0]);
    return 1;
  }

  const char *filepath = argv[1];
  GAParams params = {.pop_size = (argc > 2) ? atoi(argv[2]) : 512,
                     .generations = (argc > 3) ? atoi(argv[3]) : 1000,
                     .tournament_k = 4,
                     .crossover_rate = 0.85,
                     .mutation_rate = 0.15,
                     .elitism_count = 1,
                     .seed = (argc > 4) ? (uint32_t)atoi(argv[4]) : 42U};

  if (omp_get_num_devices() == 0) {
    fprintf(stderr, "Aviso: nenhuma GPU encontrada; os kernels vao rodar na "
                    "CPU (use OMP_TARGET_OFFLOAD=MANDATORY para exigir GPU)\n");
  }

  TSPInstance *tsp = tsp_load(filepath);
  if (!tsp)
    return 1;
  int n = tsp->dimension;
  int *dist = tsp->dist_matrix;
  size_t dist_len = (size_t)n * n;

  Population *pop = ga_pop_create(params.pop_size, n);
  Population *next_pop = ga_pop_create(params.pop_size, n);

  // Inicializa o runtime da GPU fora da medição de tempo
  int on_host = 1;
#pragma omp target map(from : on_host)
  on_host = omp_is_initial_device();

  GpuTimes gt = {0.0, 0.0};
  uint32_t rng = params.seed;
  double t_start = get_time_sec();

  // Dados residentes na GPU durante toda a execução
  double t0 = get_time_sec();
#pragma omp target enter data map(to : dist[0 : dist_len])
  gt.transfer += get_time_sec() - t0;
  gpu_map_population(pop);
  gpu_map_population(next_pop);

  ga_pop_init(pop, params.seed);
  gpu_evaluate_population(pop, dist, &gt);
  ga_update_best(pop);

  for (int gen = 0; gen < params.generations; gen++) {
    ga_step_generation(pop, next_pop, &params, &rng);

    Population *tmp = pop;
    pop = next_pop;
    next_pop = tmp;

    gpu_evaluate_population(pop, dist, &gt);
    ga_update_best(pop);
  }

  gpu_unmap_population(pop);
  gpu_unmap_population(next_pop);
#pragma omp target exit data map(delete : dist[0 : dist_len])

  double total = get_time_sec() - t_start;

  printf("instance=%s,cities=%d,pop=%d,gens=%d,seed=%u,device=%s,"
         "best_cost=%d,time_sec=%.6f,kernel_sec=%.6f,transfer_sec=%.6f,"
         "cpu_sec=%.6f\n",
         tsp->name, n, params.pop_size, params.generations, params.seed,
         on_host ? "host" : "gpu", pop->best_fitness, total, gt.kernel,
         gt.transfer, total - gt.kernel - gt.transfer);

  ga_pop_free(pop);
  ga_pop_free(next_pop);
  tsp_free(tsp);
  return 0;
}
