#include <stdio.h>
#include <stdlib.h>
#include "../common/tsp.h"
#include "../common/ga.h"

#ifdef _WIN32
#include <windows.h>
static double get_time_sec(void) {
    LARGE_INTEGER freq, counter;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)freq.QuadPart;
}
#else
#include <time.h>
static double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
#endif

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Uso: %s <arquivo.tsp> [pop_size] [generations] [seed]\n", argv[0]);
        return 1;
    }

    const char *filepath = argv[1];
    GAParams params = {
        .pop_size = (argc > 2) ? atoi(argv[2]) : 512,
        .generations = (argc > 3) ? atoi(argv[3]) : 1000,
        .tournament_k = 4,
        .crossover_rate = 0.85,
        .mutation_rate = 0.15,
        .elitism_count = 1,
        .seed = (argc > 4) ? (uint32_t)atoi(argv[4]) : 42U
    };

    TSPInstance *tsp = tsp_load(filepath);
    if (!tsp) return 1;

    Population *pop = ga_pop_create(params.pop_size, tsp->dimension);
    Population *next_pop = ga_pop_create(params.pop_size, tsp->dimension);

    uint32_t rng = params.seed;
    double t_start = get_time_sec();

    ga_pop_init(pop, params.seed);
    ga_evaluate_population(pop, tsp->dist_matrix);
    ga_update_best(pop);

    for (int gen = 0; gen < params.generations; gen++) {
        ga_step_generation(pop, next_pop, &params, &rng);

        Population *tmp = pop;
        pop = next_pop;
        next_pop = tmp;

        ga_evaluate_population(pop, tsp->dist_matrix);
        ga_update_best(pop);
    }

    double t_end = get_time_sec();

    printf("instance=%s,cities=%d,pop=%d,gens=%d,seed=%u,best_cost=%d,time_sec=%.6f\n",
           tsp->name, tsp->dimension, params.pop_size, params.generations,
           params.seed, pop->best_fitness, t_end - t_start);

    ga_pop_free(pop);
    ga_pop_free(next_pop);
    tsp_free(tsp);
    return 0;
}