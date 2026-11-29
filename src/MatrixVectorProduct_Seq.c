/*
 * SEQUENTIAL matrix-vector product (exercise 3)
 *
 * Same data as the parallel versions (Strategy I and II), in order to
 * compute absolute Speed Up and Efficiency:  S(p) = T_seq / T(p).
 *
 * When run, it asks for m (rows) and n (columns) from the keyboard.
 * Only the time of the matrix-vector product is measured.
 *
 * Compile:  gcc -O2 MatrixVectorProduct_Seq.c -o sequential
 *            (mpicc also works; from Code Runner run it with 1 process)
 */

#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Matrix-vector product: w = a * v, with a of size ROWS x COLS (row-major) */
void prod_mat_vett(double w[], double *a, int ROWS, int COLS, double v[])
{
    int i, j;
    for (i = 0; i < ROWS; i++) {
        w[i] = 0;
        for (j = 0; j < COLS; j++)
            w[i] += a[i * COLS + j] * v[j];
    }
}

/* Reads a positive integer from the keyboard (asks again if the input is invalid) */
int read_int(const char *msg)
{
    int x;
    for (;;) {
        printf("%s", msg);
        fflush(stdout);
        if (scanf("%d", &x) == 1 && x > 0)
            return x;
        printf("Invalid value.\n");
        while (getchar() != '\n' && !feof(stdin)) ;   /* discard the invalid input */
    }
}

/* Current time in seconds (monotonic clock, high resolution) */
double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(void)
{
    int m, n, i, j;
    double *A, *v, *w;
    double t_start, t_seq;

    m = read_int("Enter the number of rows m = ");
    n = read_int("Enter the number of columns n = ");

    A = malloc((size_t)m * n * sizeof(double));
    v = malloc(n * sizeof(double));
    w = malloc(m * sizeof(double));
    if (A == NULL || v == NULL || w == NULL) {
        printf("Error: not enough memory\n");
        return 1;
    }

    /* Same data as in the parallel versions */
    for (j = 0; j < n; j++)
        v[j] = j;

    for (i = 0; i < m; i++) {
        double pot = 1.0;                       /* (1/2)^j without using pow */
        for (j = 0; j < n; j++) {
            if (j == 0)
                A[i * n + j] = 1.0 / (i + 1) - 1;
            else
                A[i * n + j] = 1.0 / (i + 1) - pot;
            pot *= 0.5;
        }
    }

    if (n < 11 && m < 11) {
        printf("v = \n");
        for (j = 0; j < n; j++) printf("%f ", v[j]);
        printf("\nA = \n");
        for (i = 0; i < m; i++) {
            for (j = 0; j < n; j++) printf("%f ", A[i * n + j]);
            printf("\n");
        }
    }

    /* ---------------- Computation and time measurement ---------------- */
    t_start = now();
    prod_mat_vett(w, A, m, n, v);
    t_seq = now() - t_start;

    if (n < 11 && m < 11) {
        printf("w = \n");
        for (i = 0; i < m; i++) printf("%f ", w[i]);
        printf("\n");
    }

    printf("\nSequential | m = %d  n = %d  time = %e s\n", m, n, t_seq);

    free(A); free(v); free(w);
    return 0;
}