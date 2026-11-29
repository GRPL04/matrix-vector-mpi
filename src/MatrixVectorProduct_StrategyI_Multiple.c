/* --------------------------------------------------------------------------
  PURPOSE
  Parallel matrix-vector product with Strategy I (ROW blocks).
--------------------------------------------------------------------------
  HOW IT WORKS
  1. Runs through m = n = 100, 200, 400, ..., 6400 (doubling each time).
     With 6400 the matrix takes ~330 MB; with 12800 it would take ~1.3 GB plus the
     same amount spread over the processes.
  2. P0 generates A and v (not timed).
  3. The whole algorithm is timed: sending v (Bcast), distributing the
     row blocks (Scatterv), local product and gathering of w (Gatherv).
     There is no sum between processes: each one computes complete components of w.
  4. Before measuring, a warm-up product is done (not timed)
     so that the data is already in memory and the first time is not inflated.
  5. It works even if m is not divisible by p (the leftover rows
     are given to the first processes).
  Usage:  mpirun -np p ./program   (runs through N = 100 ... 6400 by itself)
  Prints one line per N:  N  Time_1  Time_2  Time_3  w[0]
  Times in seconds, with a decimal comma to paste into Excel.
-------------------------------------------------------------------------- */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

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

static void abort_with_error(int menum, const char *msg)
{
	fprintf(stderr, "[Process %d] ERROR: %s\n", menum, msg);
	MPI_Abort(MPI_COMM_WORLD, 1);
}

/* Complete parallel algorithm of Strategy I */
static void parallel_product(double *A, double *v, double *w, double *localA, double *local_w,
                              int n, int local_m, int *sendcounts, int *displs,
                              int *rows, int *recvdispls)
{
	MPI_Bcast(v, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
	MPI_Scatterv(A, sendcounts, displs, MPI_DOUBLE,
	             localA, local_m * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
	prod_mat_vett(local_w, localA, local_m, n, v);
	MPI_Gatherv(local_w, local_m, MPI_DOUBLE,
	            w, rows, recvdispls, MPI_DOUBLE, 0, MPI_COMM_WORLD);
}

int main (int argc, char **argv)
{
	int menum, nproc, k, rep, q, m, n, local_m;
	double *A = NULL, *v, *w = NULL, *localA, *local_w;
	double T_start, T_elapsed, T_max, times[REPETITIONS];

	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &menum);
	MPI_Comm_size(MPI_COMM_WORLD, &nproc);

	int *rows       = (int*)malloc(nproc * sizeof(int));
	int *sendcounts = (int*)malloc(nproc * sizeof(int));
	int *displs     = (int*)malloc(nproc * sizeof(int));
	int *recvdispls = (int*)malloc(nproc * sizeof(int));

	if (menum == 0)
	{
		printf("\n=== Matrix-vector product - Strategy I (rows) | p = %d ===\n", nproc);
		printf("N\tTime_1\tTime_2\tTime_3\tw[0]\n");
		fflush(stdout);
	}

	n = N_INITIAL;
	for (k = 0; k < NUM_N_VALUES; k++, n *= 2)
	{
		m = n;

		/* Load distribution: the first "m % p" processes get one extra row */
		for (q = 0; q < nproc; q++)
		{
			rows[q]       = m / nproc + (q < m % nproc ? 1 : 0);
			recvdispls[q] = (q == 0) ? 0 : recvdispls[q - 1] + rows[q - 1];
			sendcounts[q] = rows[q] * n;
			displs[q]     = recvdispls[q] * n;
		}
		local_m = rows[menum];

		v       = (double*)malloc(n * sizeof(double));
		localA  = (double*)malloc((size_t)(local_m > 0 ? local_m : 1) * n * sizeof(double));
		local_w = (double*)malloc((local_m > 0 ? local_m : 1) * sizeof(double));
		if (v == NULL || localA == NULL || local_w == NULL)
			abort_with_error(menum, "not enough memory for the local data.");

		/* P0 generates the data (not timed) */
		if (menum == 0)
		{
			A = (double*)malloc((size_t)m * n * sizeof(double));
			w = (double*)malloc(m * sizeof(double));
			if (A == NULL || w == NULL)
				abort_with_error(menum, "not enough memory for the matrix.");
			generate_data(A, v, m, n);
		}

		/* Warm-up product, not timed */
		parallel_product(A, v, w, localA, local_w, n, local_m, sendcounts, displs, rows, recvdispls);

		/* REPETITIONS measurements on the same data */
		for (rep = 0; rep < REPETITIONS; rep++)
		{
			MPI_Barrier(MPI_COMM_WORLD);
			T_start = MPI_Wtime();

			parallel_product(A, v, w, localA, local_w, n, local_m, sendcounts, displs, rows, recvdispls);

			MPI_Barrier(MPI_COMM_WORLD);
			T_elapsed = MPI_Wtime() - T_start;

			/* Execution time = maximum over the processes */
			MPI_Reduce(&T_elapsed, &T_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

			if (menum == 0) times[rep] = T_max;
		}

		/* Table row */
		if (menum == 0)
		{
			printf("%d", n);
			for (rep = 0; rep < REPETITIONS; rep++) print_num(times[rep]);
			print_num(w[0]);
			printf("\n");
			fflush(stdout);
			free(A); free(w);
		}

		free(v); free(localA); free(local_w);
	}

	free(rows); free(sendcounts); free(displs); free(recvdispls);
	MPI_Finalize();
	return 0;
}