#include "ga.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>

uint32_t ga_rand_u32(uint32_t *state) {
  uint32_t x = *state;
  if (x == 0)
    x = 2463534242U;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *state = x;
  return x;
}

double ga_rand_double(uint32_t *state) {
  return (double)ga_rand_u32(state) / (double)UINT32_MAX;
}

// Hash (lowbias32) para derivar um estado de RNG independente por filho.
// Nunca retorna 0, que travaria o xorshift.
static inline uint32_t mix32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x ? x : 1U;
}

int ga_rand_int(uint32_t *state, int min, int max_exclusive) {
  if (max_exclusive <= min)
    return min;
  return min + (int)(ga_rand_u32(state) % (uint32_t)(max_exclusive - min));
}

Population *ga_pop_create(int pop_size, int num_cities) {
  Population *pop = (Population *)calloc(1, sizeof(Population));
  pop->pop_size = pop_size;
  pop->num_cities = num_cities;
  pop->genes = (int *)malloc((size_t)pop_size * num_cities * sizeof(int));
  pop->fitness = (int *)malloc((size_t)pop_size * sizeof(int));
  pop->best_route = (int *)malloc((size_t)num_cities * sizeof(int));
  pop->best_fitness = INT_MAX;
  pop->best_idx = 0;
  return pop;
}

void ga_pop_free(Population *pop) {
  if (!pop)
    return;
  free(pop->genes);
  free(pop->fitness);
  free(pop->best_route);
  free(pop);
}

// Inicializa cada indivíduo como uma permutação aleatória (Fisher-Yates)
void ga_pop_init(Population *pop, uint32_t seed) {
  int n = pop->num_cities;
  uint32_t rng = seed ? seed : 42U;

  for (int i = 0; i < pop->pop_size; i++) {
    int *route = &pop->genes[i * n];
    for (int j = 0; j < n; j++) {
      route[j] = j;
    }
    for (int j = n - 1; j > 0; j--) {
      int k = ga_rand_int(&rng, 0, j + 1);
      int tmp = route[j];
      route[j] = route[k];
      route[k] = tmp;
    }
  }
}

void ga_evaluate_population(Population *pop, const int *dist_matrix) {
  int n = pop->num_cities;
  for (int i = 0; i < pop->pop_size; i++) {
    pop->fitness[i] = tsp_route_cost(&pop->genes[i * n], n, dist_matrix);
  }
}

void ga_update_best(Population *pop) {
  int best_i = 0;
  int best_f = pop->fitness[0];
  for (int i = 1; i < pop->pop_size; i++) {
    if (pop->fitness[i] < best_f) {
      best_f = pop->fitness[i];
      best_i = i;
    }
  }
  pop->best_idx = best_i;
  if (best_f < pop->best_fitness) {
    pop->best_fitness = best_f;
    memcpy(pop->best_route, &pop->genes[best_i * pop->num_cities],
           pop->num_cities * sizeof(int));
  }
}

int ga_select_tournament(const Population *pop, int k, uint32_t *seed) {
  int best_idx = ga_rand_int(seed, 0, pop->pop_size);
  int best_fit = pop->fitness[best_idx];

  for (int i = 1; i < k; i++) {
    int candidate = ga_rand_int(seed, 0, pop->pop_size);
    if (pop->fitness[candidate] < best_fit) {
      best_fit = pop->fitness[candidate];
      best_idx = candidate;
    }
  }
  return best_idx;
}

// Order Crossover (OX)
void ga_crossover_ox(const int *parent1, const int *parent2, int *child, int n,
                     uint32_t *seed, unsigned char *used) {
  if (n <= 0)
    return;
  int a = ga_rand_int(seed, 0, n);
  int b = ga_rand_int(seed, 0, n);
  if (a > b) {
    int tmp = a;
    a = b;
    b = tmp;
  }

  // Buffer reaproveitado entre chamadas: precisa ser zerado a cada filho
  memset(used, 0, (size_t)n);

  // Copia segmento [a, b] do parent1
  for (int i = a; i <= b; i++) {
    child[i] = parent1[i];
    used[parent1[i]] = 1;
  }

  // Preenche o restante mantendo a ordem relativa do parent2
  int curr = (b + 1) % n;
  for (int i = 0; i < n; i++) {
    int gene = parent2[(b + 1 + i) % n];
    if (!used[gene]) {
      child[curr] = gene;
      used[gene] = 1;
      curr = (curr + 1) % n;
    }
  }
}

void ga_mutate_swap(int *route, int n, uint32_t *seed) {
  int i = ga_rand_int(seed, 0, n);
  int j = ga_rand_int(seed, 0, n);
  int tmp = route[i];
  route[i] = route[j];
  route[j] = tmp;
}

// Mutação por inversão (2-opt aleatório): excelente para qualidade de rota no
// TSP
void ga_mutate_inversion(int *route, int n, uint32_t *seed) {
  int i = ga_rand_int(seed, 0, n);
  int j = ga_rand_int(seed, 0, n);
  if (i > j) {
    int tmp = i;
    i = j;
    j = tmp;
  }
  while (i < j) {
    int tmp = route[i];
    route[i] = route[j];
    route[j] = tmp;
    i++;
    j--;
  }
}

uint32_t ga_child_seed(uint32_t base, int i) {
  return mix32(base + (uint32_t)i * 0x9E3779B9U);
}

void ga_apply_elitism(const Population *current, Population *next, int elite) {
  int n = current->num_cities;
  if (elite <= 0)
    return;
  // Preserva o melhor indivíduo atual na posição 0
  memcpy(&next->genes[0], &current->genes[current->best_idx * n],
         n * sizeof(int));
  // Se elitism_count > 1, preenche as primeiras posições com o melhor global
  for (int e = 1; e < elite && e < current->pop_size; e++) {
    memcpy(&next->genes[e * n], current->best_route, n * sizeof(int));
  }
}

void ga_breed_child(const Population *current, Population *next,
                    const GAParams *params, int i, uint32_t base,
                    unsigned char *used) {
  int n = current->num_cities;
  uint32_t rng = ga_child_seed(base, i);

  int p1 = ga_select_tournament(current, params->tournament_k, &rng);
  int p2 = ga_select_tournament(current, params->tournament_k, &rng);

  int *child = &next->genes[i * n];
  if (ga_rand_double(&rng) < params->crossover_rate) {
    ga_crossover_ox(&current->genes[p1 * n], &current->genes[p2 * n], child, n,
                    &rng, used);
  } else {
    memcpy(child, &current->genes[p1 * n], n * sizeof(int));
  }

  if (ga_rand_double(&rng) < params->mutation_rate) {
    ga_mutate_inversion(child, n, &rng);
  }
}

void ga_step_generation(Population *current, Population *next,
                        const GAParams *params, uint32_t *seed) {
  int elite = params->elitism_count;

  // 1. Elitismo
  ga_apply_elitism(current, next, elite);

  // Um único sorteio por geração; cada filho deriva dele o próprio RNG
  // (ga_child_seed), então as versões paralelas reproduzem este resultado.
  uint32_t base = ga_rand_u32(seed);

  // 2. Seleção + Crossover + Mutação para o restante da população
  unsigned char *used = malloc((size_t)current->num_cities);
  for (int i = elite; i < current->pop_size; i++) {
    ga_breed_child(current, next, params, i, base, used);
  }
  free(used);
}
