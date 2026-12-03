// Versão MPI + OpenMP: modelo de ilhas.
//
// - Cada processo MPI é uma ilha com população própria (a população total é
//   dividida entre as ilhas).
// - Dentro da ilha, a avaliação de fitness e a geração dos filhos são
//   paralelizadas com threads OpenMP.
// - A cada `migration_interval` gerações, as ilhas trocam seus `num_migrants`
//   melhores indivíduos numa topologia em anel (rank -> rank+1); os migrantes
//   recebidos substituem os piores da ilha.
//
// Com 1 processo, o resultado é idêntico ao da versão sequencial (mesma
// semente), independentemente do número de threads.

#include "../common/ga.h"
#include "../common/tsp.h"
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------------------
// Operadores paralelizados com OpenMP
// ---------------------------------------------------------------------------

static void omp_evaluate_population(Population *pop, const int *dist_matrix) {
  int n = pop->num_cities;
#pragma omp parallel for schedule(static)
  for (int i = 0; i < pop->pop_size; i++) {
    pop->fitness[i] = tsp_route_cost(&pop->genes[i * n], n, dist_matrix);
  }
}

static void omp_step_generation(Population *current, Population *next,
                                const GAParams *params, uint32_t *seed) {
  int n = current->num_cities;
  int elite = params->elitism_count;

  ga_apply_elitism(current, next, elite);

  // Mesmo esquema da versão sequencial: um sorteio por geração e um RNG
  // derivado por filho, então o resultado não depende do número de threads.
  uint32_t base = ga_rand_u32(seed);

#pragma omp parallel
  {
    // Um buffer por thread, reaproveitado por todos os filhos dela
    unsigned char *used = malloc((size_t)n);
#pragma omp for schedule(static)
    for (int i = elite; i < current->pop_size; i++) {
      ga_breed_child(current, next, params, i, base, used);
    }
    free(used);
  }
}

// ---------------------------------------------------------------------------
// Migração entre ilhas (anel)
// ---------------------------------------------------------------------------

static const int *g_sort_fitness; // usado só pelo qsort abaixo

static int cmp_by_fitness(const void *a, const void *b) {
  int fa = g_sort_fitness[*(const int *)a];
  int fb = g_sort_fitness[*(const int *)b];
  return (fa > fb) - (fa < fb);
}

// Envia os `m` melhores para o próximo rank e substitui os `m` piores pelos
// recebidos do rank anterior. Cada migrante vai como [fitness, rota...].
static void migrate_ring(Population *pop, int m, int rank, int size,
                         int *order, int *send_buf, int *recv_buf) {
  int n = pop->num_cities;
  int stride = n + 1;

  for (int i = 0; i < pop->pop_size; i++)
    order[i] = i;
  g_sort_fitness = pop->fitness;
  qsort(order, (size_t)pop->pop_size, sizeof(int), cmp_by_fitness);

  for (int k = 0; k < m; k++) {
    int idx = order[k];
    send_buf[k * stride] = pop->fitness[idx];
    memcpy(&send_buf[k * stride + 1], &pop->genes[idx * n], n * sizeof(int));
  }

  int dest = (rank + 1) % size;
  int src = (rank - 1 + size) % size;
  MPI_Sendrecv(send_buf, m * stride, MPI_INT, dest, 0, recv_buf, m * stride,
               MPI_INT, src, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

  for (int k = 0; k < m; k++) {
    int idx = order[pop->pop_size - 1 - k];
    pop->fitness[idx] = recv_buf[k * stride];
    memcpy(&pop->genes[idx * n], &recv_buf[k * stride + 1], n * sizeof(int));
  }
}

// ---------------------------------------------------------------------------

int main(int argc, char **argv) {
  int provided;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  if (argc < 2) {
    if (rank == 0)
      fprintf(stderr,
              "Uso: %s <arquivo.tsp> [pop_total] [generations] [seed] "
              "[migration_interval] [num_migrants]\n"
              "  pop_total e dividida entre os processos MPI (ilhas)\n",
              argv[0]);
    MPI_Finalize();
    return 1;
  }

  const char *filepath = argv[1];
  int pop_total = (argc > 2) ? atoi(argv[2]) : 512;
  int migration_interval = (argc > 5) ? atoi(argv[5]) : 50;
  int num_migrants = (argc > 6) ? atoi(argv[6]) : 2;

  // Divide a população total entre as ilhas (o resto vai para as primeiras)
  int local_pop = pop_total / size + (rank < pop_total % size ? 1 : 0);

  GAParams params = {.pop_size = local_pop,
                     .generations = (argc > 3) ? atoi(argv[3]) : 1000,
                     .tournament_k = 4,
                     .crossover_rate = 0.85,
                     .mutation_rate = 0.15,
                     .elitism_count = 1,
                     .seed = (argc > 4) ? (uint32_t)atoi(argv[4]) : 42U};

  // Cada ilha recebe uma semente diferente; a ilha 0 usa a semente base, para
  // que a execução com 1 processo reproduza a versão sequencial.
  uint32_t island_seed = params.seed + (uint32_t)rank * 0x9E3779B9U;
  if (island_seed == 0)
    island_seed = 1;

  // Todas as ilhas precisam usar o mesmo número de migrantes (mesmo tamanho de
  // mensagem), então o limite usa a menor ilha.
  int min_pop = pop_total / size;
  if (min_pop < 2) {
    if (rank == 0)
      fprintf(stderr, "Erro: pop_total (%d) precisa ser >= 2 * processos (%d)\n",
              pop_total, size);
    MPI_Finalize();
    return 1;
  }
  if (num_migrants > min_pop / 2)
    num_migrants = min_pop / 2;
  int do_migration = size > 1 && migration_interval > 0 && num_migrants > 0;

  TSPInstance *tsp = tsp_load(filepath);
  int ok = tsp != NULL, all_ok;
  MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
  if (!all_ok) {
    tsp_free(tsp);
    MPI_Finalize();
    return 1;
  }
  int n = tsp->dimension;

  Population *pop = ga_pop_create(params.pop_size, n);
  Population *next_pop = ga_pop_create(params.pop_size, n);

  int *order = malloc((size_t)params.pop_size * sizeof(int));
  int *send_buf = malloc((size_t)num_migrants * (n + 1) * sizeof(int));
  int *recv_buf = malloc((size_t)num_migrants * (n + 1) * sizeof(int));

  uint32_t rng = island_seed;
  double comm_time = 0.0;

  MPI_Barrier(MPI_COMM_WORLD);
  double t_start = MPI_Wtime();

  ga_pop_init(pop, island_seed);
  omp_evaluate_population(pop, tsp->dist_matrix);
  ga_update_best(pop);

  for (int gen = 0; gen < params.generations; gen++) {
    omp_step_generation(pop, next_pop, &params, &rng);

    Population *tmp = pop;
    pop = next_pop;
    next_pop = tmp;

    omp_evaluate_population(pop, tsp->dist_matrix);
    ga_update_best(pop);

    // Superpasso BSP: sincronização entre ilhas via migração
    if (do_migration && (gen + 1) % migration_interval == 0 &&
        gen + 1 < params.generations) {
      double t0 = MPI_Wtime();
      migrate_ring(pop, num_migrants, rank, size, order, send_buf, recv_buf);
      comm_time += MPI_Wtime() - t0;
      ga_update_best(pop);
    }
  }

  // Melhor solução global entre todas as ilhas
  struct {
    int cost;
    int rank;
  } local_best = {pop->best_fitness, rank}, global_best;
  double t0 = MPI_Wtime();
  MPI_Reduce(&local_best, &global_best, 1, MPI_2INT, MPI_MINLOC, 0,
             MPI_COMM_WORLD);
  comm_time += MPI_Wtime() - t0;

  double local_time = MPI_Wtime() - t_start;
  double max_time, max_comm;
  MPI_Reduce(&local_time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0,
             MPI_COMM_WORLD);
  MPI_Reduce(&comm_time, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0,
             MPI_COMM_WORLD);

  if (rank == 0) {
    printf("instance=%s,cities=%d,pop=%d,gens=%d,seed=%u,procs=%d,threads=%d,"
           "mig_interval=%d,migrants=%d,best_cost=%d,time_sec=%.6f,"
           "comm_sec=%.6f\n",
           tsp->name, n, pop_total, params.generations, params.seed, size,
           omp_get_max_threads(), migration_interval, num_migrants,
           global_best.cost, max_time, max_comm);
  }

  free(order);
  free(send_buf);
  free(recv_buf);
  ga_pop_free(pop);
  ga_pop_free(next_pop);
  tsp_free(tsp);
  MPI_Finalize();
  return 0;
}
