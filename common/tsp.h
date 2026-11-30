#ifndef TSP_H
#define TSP_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char name[128];
    int dimension;      // Número de cidades (N)
    double *x;          // Coordenadas X [N]
    double *y;          // Coordenadas Y [N]
    int *dist_matrix;   // Matriz de distâncias achatada [N * N] (padrão TSPLIB EUC_2D)
} TSPInstance;

// Lê arquivo .tsp (formato EUC_2D do TSPLIB) e pré-calcula a matriz de distâncias
TSPInstance* tsp_load(const char *filepath);

// Libera memória da instância
void tsp_free(TSPInstance *tsp);

// Calcula o custo total de uma rota (permutação de tamanho N)
int tsp_route_cost(const int *route, int n, const int *dist_matrix);

#ifdef __cplusplus
}
#endif

#endif // TSP_H