/* --------------------------------------------------------------------------
  PURPOSE
  Parallel matrix-vector product with Strategy II (COLUMN blocks)
  and sum of the partial vectors with the 2nd summation strategy (binary tree).
--------------------------------------------------------------------------
  HOW IT WORKS
  1. Runs through m = n = 100, 200, 400, ..., 6400 (doubling each time).
     With 6400 the matrix takes ~330 MB; P0 needs twice that (A and its copy
     reordered by column blocks) plus the distributed space: ~1 GB.
  2. P0 generates A and v (not timed).
  3. The whole algorithm is timed: P0 reorders A into contiguous column
     blocks, distribution of A and v (Scatterv), local product (each process
     gets a partial vector of length m) and sum of the partial vectors
     with the 2nd strategy (binary tree,
     log2(p) steps).
  4. Before measuring, a warm-up product is done (not timed)
     so that the data is already in memory and the first time is not inflated.
  5. It works even if n is not divisible by p (the leftover columns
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

/* --- 2nd SUMMATION STRATEGY: binary tree, log2(p) steps ---
   In the step with distance "dist" (1, 2, 4, ...):
     - if menum is a multiple of 2*dist, it receives from menum+dist (if it exists) and adds;
     - otherwise it sends its vector to menum-dist and stops.
   Example with p = 8:  1->0 3->2 5->4 7->6 | 2->0 6->4 | 4->0
   It also works if p is not a power of 2. */
static void sum_partials(double *local_w, double *recv_w, int m, int menum, int nproc)
{
	int dist, i, recvBy, sendTo;
	MPI_Status info;

	for (dist = 1; dist < nproc; dist *= 2)
	{
		if (menum % (2 * dist) == 0)
		{
			recvBy = menum + dist;
			if (recvBy < nproc)
			{
				MPI_Recv(recv_w, m, MPI_DOUBLE, recvBy, dist, MPI_COMM_WORLD, &info);
				for (i = 0; i < m; i++)
					local_w[i] = local_w[i] + recv_w[i];
			}
		}
		else
		{
			sendTo = menum - dist;
			MPI_Send(local_w, m, MPI_DOUBLE, sendTo, dist, MPI_COMM_WORLD);
			break;   /* this process has already handed over its partial sum */
		}
	}
}

/* Complete parallel algorithm of Strategy II */
static void parallel_product(double *A, double *Abuf, double *v, double *w,
                              double *localA, double *local_v, double *local_w, double *recv_w,
                              int m, int n, int local_n, int *cols, int *col_start,
                              int *sendcounts, int *displs, int menum, int nproc)
{
	int q, i, j;
	size_t pos = 0;

	/* P0 reorders A: each column block becomes contiguous (stored row-major) */
	if (menum == 0)
		for (q = 0; q < nproc; q++)
			for (i = 0; i < m; i++)
				for (j = 0; j < cols[q]; j++)
					Abuf[pos++] = A[(size_t)i * n + col_start[q] + j];

	MPI_Scatterv(Abuf, sendcounts, displs, MPI_DOUBLE,
	             localA, m * local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
	MPI_Scatterv(v, cols, col_start, MPI_DOUBLE,
	             local_v, local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

	/* Partial vector of length m */
	prod_mat_vett(local_w, localA, m, local_n, local_v);

	/* Sum of the partial vectors on P0 */
	sum_partials(local_w, recv_w, m, menum, nproc);

	if (menum == 0)
		for (i = 0; i < m; i++) w[i] = local_w[i];
}

int main (int argc, char **argv)
{
	int menum, nproc, k, rep, q, m, n, local_n;
	double *A = NULL, *Abuf = NULL, *v = NULL, *w = NULL;
	double *localA, *local_v, *local_w, *recv_w;
	double T_start, T_elapsed, T_max, times[REPETITIONS];

	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &menum);
	MPI_Comm_size(MPI_COMM_WORLD, &nproc);

	int *cols       = (int*)malloc(nproc * sizeof(int));
	int *col_start  = (int*)malloc(nproc * sizeof(int));
	int *sendcounts = (int*)malloc(nproc * sizeof(int));
	int *displs     = (int*)malloc(nproc * sizeof(int));

	if (menum == 0)
	{
		printf("\n=== Matrix-vector product - Strategy II (columns, tree sum) | p = %d ===\n", nproc);
		printf("N\tTime_1\tTime_2\tTime_3\tw[0]\n");
		fflush(stdout);
	}

	n = N_INITIAL;
	for (k = 0; k < NUM_N_VALUES; k++, n *= 2)
	{
		m = n;

		/* Load distribution: the first "n % p" processes get one extra column */
		for (q = 0; q < nproc; q++)
		{
			cols[q]       = n / nproc + (q < n % nproc ? 1 : 0);
			col_start[q]  = (q == 0) ? 0 : col_start[q - 1] + cols[q - 1];
			sendcounts[q] = m * cols[q];
			displs[q]     = m * col_start[q];
		}
		local_n = cols[menum];

		localA  = (double*)malloc((size_t)m * (local_n > 0 ? local_n : 1) * sizeof(double));
		local_v = (double*)malloc((local_n > 0 ? local_n : 1) * sizeof(double));
		local_w = (double*)malloc(m * sizeof(double));
		recv_w  = (double*)malloc(m * sizeof(double));
		if (localA == NULL || local_v == NULL || local_w == NULL || recv_w == NULL)
			abort_with_error(menum, "not enough memory for the local data.");

		/* P0 generates the data (not timed) */
		if (menum == 0)
		{
			A    = (double*)malloc((size_t)m * n * sizeof(double));
			Abuf = (double*)malloc((size_t)m * n * sizeof(double));
			v    = (double*)malloc(n * sizeof(double));
			w    = (double*)malloc(m * sizeof(double));
			if (A == NULL || Abuf == NULL || v == NULL || w == NULL)
				abort_with_error(menum, "not enough memory for the matrix.");
			generate_data(A, v, m, n);
		}

		/* Warm-up product, not timed */
		parallel_product(A, Abuf, v, w, localA, local_v, local_w, recv_w,
		                  m, n, local_n, cols, col_start, sendcounts, displs, menum, nproc);

		/* REPETITIONS measurements on the same data */
		for (rep = 0; rep < REPETITIONS; rep++)
		{
			MPI_Barrier(MPI_COMM_WORLD);
			T_start = MPI_Wtime();

			parallel_product(A, Abuf, v, w, localA, local_v, local_w, recv_w,
			                  m, n, local_n, cols, col_start, sendcounts, displs, menum, nproc);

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
			free(A); free(Abuf); free(v); free(w);
		}

		free(localA); free(local_v); free(local_w); free(recv_w);
	}

	free(cols); free(col_start); free(sendcounts); free(displs);
	MPI_Finalize();
	return 0;
}