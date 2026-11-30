#include "tsp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>

// Arredondamento padrão oficial do TSPLIB para EUC_2D: (int)(d + 0.5)
static inline int euc_2d(double x1, double y1, double x2, double y2) {
    double dx = x1 - x2;
    double dy = y1 - y2;
    double dist = sqrt(dx * dx + dy * dy);
    return (int)(dist + 0.5);
}

static void trim_whitespace(char *str) {
    char *end;
    while (isspace((unsigned char)*str)) str++;
    if (*str == 0) return;
    end = str + strlen(str) - 1;
    while (end > str && isspace((unsigned char)*end)) end--;
    end[1] = '\0';
}

TSPInstance* tsp_load(const char *filepath) {
    FILE *fp = fopen(filepath, "r");
    if (!fp) {
        fprintf(stderr, "Erro ao abrir arquivo TSPLIB: %s\n", filepath);
        return NULL;
    }

    TSPInstance *tsp = (TSPInstance*)calloc(1, sizeof(TSPInstance));
    if (!tsp) {
        fclose(fp);
        return NULL;
    }

    char line[512];
    int reading_coords = 0;
    int coords_read = 0;

    while (fgets(line, sizeof(line), fp)) {
        trim_whitespace(line);
        if (strlen(line) == 0 || strcmp(line, "EOF") == 0) continue;

        if (!reading_coords) {
            if (strncmp(line, "NAME", 4) == 0) {
                char *colon = strchr(line, ':');
                if (colon) {
                    colon++;
                    while (isspace((unsigned char)*colon)) colon++;
                    strncpy(tsp->name, colon, sizeof(tsp->name) - 1);
                }
            } else if (strncmp(line, "DIMENSION", 9) == 0) {
                char *colon = strchr(line, ':');
                if (colon) {
                    tsp->dimension = atoi(colon + 1);
                }
            } else if (strncmp(line, "EDGE_WEIGHT_TYPE", 16) == 0) {
                if (strstr(line, "EUC_2D") == NULL) {
                    fprintf(stderr, "Aviso: EDGE_WEIGHT_TYPE nao e EUC_2D (%s)\n", line);
                }
            } else if (strcmp(line, "NODE_COORD_SECTION") == 0) {
                if (tsp->dimension <= 0) {
                    fprintf(stderr, "Erro: DIMENSION invalida antes de NODE_COORD_SECTION\n");
                    tsp_free(tsp);
                    fclose(fp);
                    return NULL;
                }
                tsp->x = (double*)malloc(tsp->dimension * sizeof(double));
                tsp->y = (double*)malloc(tsp->dimension * sizeof(double));
                reading_coords = 1;
            }
        } else {
            int id;
            double cx, cy;
            if (sscanf(line, "%d %lf %lf", &id, &cx, &cy) == 3) {
                if (coords_read < tsp->dimension) {
                    tsp->x[coords_read] = cx;
                    tsp->y[coords_read] = cy;
                    coords_read++;
                }
            }
        }
    }

    fclose(fp);

    if (coords_read != tsp->dimension) {
        fprintf(stderr, "Erro: esperado %d coordenadas, mas foram lidas %d\n", tsp->dimension, coords_read);
        tsp_free(tsp);
        return NULL;
    }

    // Pré-calcula a matriz de distâncias N x N em array 1D
    int n = tsp->dimension;
    tsp->dist_matrix = (int*)malloc((size_t)n * n * sizeof(int));
    for (int i = 0; i < n; i++) {
        tsp->dist_matrix[i * n + i] = 0;
        for (int j = i + 1; j < n; j++) {
            int d = euc_2d(tsp->x[i], tsp->y[i], tsp->x[j], tsp->y[j]);
            tsp->dist_matrix[i * n + j] = d;
            tsp->dist_matrix[j * n + i] = d;
        }
    }

    return tsp;
}

void tsp_free(TSPInstance *tsp) {
    if (!tsp) return;
    free(tsp->x);
    free(tsp->y);
    free(tsp->dist_matrix);
    free(tsp);
}

int tsp_route_cost(const int *route, int n, const int *dist_matrix) {
    int total = 0;
    for (int i = 0; i < n - 1; i++) {
        int u = route[i];
        int v = route[i + 1];
        total += dist_matrix[u * n + v];
    }
    // Volta da última cidade para a primeira
    total += dist_matrix[route[n - 1] * n + route[0]];
    return total;
}