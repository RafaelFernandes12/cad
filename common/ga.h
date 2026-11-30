#ifndef GA_H
#define GA_H

#include <stdint.h>
#include "tsp.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int pop_size;           // Tamanho da população
    int generations;        // Número de gerações
    int tournament_k;       // Tamanho do torneio (ex: 3 ou 5)
    double crossover_rate;  // Taxa de crossover (ex: 0.85)
    double mutation_rate;   // Taxa de mutação (ex: 0.05)
    int elitism_count;      // Quantos melhores indivíduos passam direto (ex: 1 ou 2)
    uint32_t seed;          // Semente base
} GAParams;

typedef struct {
    int pop_size;
    int num_cities;
    int *genes;             // Array achatado [pop_size * num_cities]
    int *fitness;           // Custo de cada rota [pop_size] (menor = melhor)
    int best_idx;           // Índice do melhor indivíduo da geração atual
    int best_fitness;       // Melhor custo encontrado até o momento
    int *best_route;        // Cópia da melhor rota global [num_cities]
} Population;

// PRNG rápido e thread-safe (Xorshift32)
uint32_t ga_rand_u32(uint32_t *state);
double ga_rand_double(uint32_t *state);
int ga_rand_int(uint32_t *state, int min, int max_exclusive);

// Alocação e inicialização
Population* ga_pop_create(int pop_size, int num_cities);
void ga_pop_free(Population *pop);
void ga_pop_init(Population *pop, uint32_t seed);

// Avaliação de fitness (CPU sequencial; fácil de paralelizar com OpenMP/CUDA)
void ga_evaluate_population(Population *pop, const int *dist_matrix);
void ga_update_best(Population *pop);

// Operadores genéticos
int ga_select_tournament(const Population *pop, int k, uint32_t *seed);
void ga_crossover_ox(const int *parent1, const int *parent2, int *child, int n, uint32_t *seed);
void ga_mutate_swap(int *route, int n, uint32_t *seed);
void ga_mutate_inversion(int *route, int n, uint32_t *seed);

// Executa uma geração completa (elitismo + torneio + OX + mutação)
void ga_step_generation(Population *current, Population *next, const GAParams *params, uint32_t *seed);

#ifdef __cplusplus
}
#endif

#endif // GA_H