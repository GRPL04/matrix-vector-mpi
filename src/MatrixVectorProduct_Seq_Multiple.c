/* --------------------------------------------------------------------------
  PURPOSE
  SEQUENTIAL matrix-vector product (A of size m x n times v), to obtain the T_S
  of the absolute Speed Up and Efficiency.
--------------------------------------------------------------------------
  HOW IT WORKS
  1. Runs through m = n = 100, 200, 400, ..., 6400 (doubling each time).
     With 6400 the matrix takes ~330 MB; with 12800 it would take ~1.3 GB.
  2. For each N it generates A and v (not timed).
  3. Before measuring it does a warm-up product (not timed) so
     that all the data is already in memory and the first time is not inflated.
  4. It times only the matrix-vector product, REPETITIONS times.
  5. It does not use MPI. If launched with mpirun -np p > 1, only one copy works.
  Usage:  gcc -O2 program.c -o program && ./program
        (or with mpicc / mpirun -np 1)
  Prints one line per N:  N  Time_1  Time_2  Time_3  w[0]
  Times in seconds, with a decimal comma to paste into Excel.
-------------------------------------------------------------------------- */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef N_INITIAL
#define N_INITIAL        100          /* first value of m = n                 */
#endif
#ifndef NUM_N_VALUES
#define NUM_N_VALUES    7            /* 100 ... 6400 (x2 each time)          */
#endif
#ifndef REPETITIONS
#define REPETITIONS     3            /* measurements per N                   */
#endif

/* Prints a number with a decimal comma, to paste it into Excel */
static void print_num(double t)
{
	char buf[64];
	snprintf(buf, sizeof buf, "%.9f", t);
	char *dot = strchr(buf, '.');
	if (dot) *dot = ',';
	printf("\t%s", buf);
}

/* Matrix-vector product: w = a * v, with a of size ROWS x COLS (row-major) */
static void prod_mat_vett(double w[], double *a, int ROWS, int COLS, double v[])
{
	int i, j;
	for (i = 0; i < ROWS; i++)
	{
		w[i] = 0;
		for (j = 0; j < COLS; j++)
			w[i] += a[(size_t)i * COLS + j] * v[j];
	}
}

/* Generates A and v (always the same data, so that w can be checked) */
static void generate_data(double *A, double *v, int m, int n)
{
	int i, j;
	for (j = 0; j < n; j++) v[j] = j;
	for (i = 0; i < m; i++)
	{
		double pot = 1.0;                       /* (1/2)^j without using pow */
		for (j = 0; j < n; j++)
		{
			A[(size_t)i * n + j] = (j == 0) ? 1.0 / (i + 1) - 1 : 1.0 / (i + 1) - pot;
			pot *= 0.5;
		}
	}
}

/* Current time in seconds (monotonic clock, high resolution) */
static double clock_now(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main (void)
{
	int k, rep, m, n;
	double *A, *v, *w;
	double T_start, times[REPETITIONS];

	/* If launched with mpirun -np > 1, only copy 0 works */
	const char *rank = getenv("OMPI_COMM_WORLD_RANK");
	if (rank == NULL) rank = getenv("PMI_RANK");
	if (rank != NULL && atoi(rank) != 0)
		return 0;

	printf("\n=== Matrix-vector product - Sequential ===\n");
	printf("N\tTime_1\tTime_2\tTime_3\tw[0]\n");
	fflush(stdout);

	n = N_INITIAL;
	for (k = 0; k < NUM_N_VALUES; k++, n *= 2)
	{
		m = n;
		A = (double*)malloc((size_t)m * n * sizeof(double));
		v = (double*)malloc(n * sizeof(double));
		w = (double*)malloc(m * sizeof(double));
		if (A == NULL || v == NULL || w == NULL)
		{
			fprintf(stderr, "ERROR: not enough memory for N = %d.\n", n);
			return 1;
		}

		/* Data generation (not timed) */
		generate_data(A, v, m, n);

		/* Warm-up product, not timed */
		prod_mat_vett(w, A, m, n, v);

		/* REPETITIONS measurements on the same data */
		for (rep = 0; rep < REPETITIONS; rep++)
		{
			T_start = clock_now();
			prod_mat_vett(w, A, m, n, v);
			times[rep] = clock_now() - T_start;
		}

		/* Table row */
		printf("%d", n);
		for (rep = 0; rep < REPETITIONS; rep++) print_num(times[rep]);
		print_num(w[0]);
		printf("\n");
		fflush(stdout);

		free(A); free(v); free(w);
	}
	return 0;
}