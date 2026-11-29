/*
 * Parallel matrix-vector product in C-MPI
 * Strategy II: COLUMN blocks
 *
 * Each process receives a block of columns of A (m x local_n) and the
 * corresponding part of v (local_n elements), computes a partial vector
 * of length m, and then all partial vectors are added up in
 * process 0 with the 2nd summation strategy (BINARY TREE), written by hand
 * with MPI_Send / MPI_Recv: log2(p) communication steps.
 *
 * Example with 8 processes:
 *   step 1:  1->0   3->2   5->4   7->6   (each receiver adds)
 *   step 2:  2->0   6->4
 *   step 3:  4->0                        (process 0 holds the total sum)
 *
 * When run, it asks for m (rows) and n (columns) from the keyboard.
 * It works with rectangular matrices (m != n) and with n not divisible
 * by the number of processes.
 */

#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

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

int main(int argc, char **argv)
{
    int nproc, me;
    int m = 0, n = 0;     /* matrix dimensions            */
    int local_n;          /* columns assigned to this process   */
    int i, j, p;
    double *A = NULL, *v = NULL, *w = NULL;          /* only on process 0 */
    double *Abuf = NULL;                             /* A reordered by blocks */
    double *localA, *local_v, *local_w, *recv_w;
    int *cols, *col_start;                           /* columns and first column of each process */
    int *sendcounts = NULL, *displs = NULL;          /* for the Scatterv of A */
    double t_start, t_local, t_max;

    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);
    MPI_Comm_rank(MPI_COMM_WORLD, &me);

    /* ---------------- Data input and initialisation (process 0) ---------------- */
    if (me == 0) {
        m = read_int("Enter the number of rows m = ");
        n = read_int("Enter the number of columns n = ");

        A = malloc((size_t)m * n * sizeof(double));
        v = malloc(n * sizeof(double));
        w = malloc(m * sizeof(double));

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
    }

    /* Everyone needs m and n */
    MPI_Bcast(&m, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    /* Column distribution: the first n % nproc processes get one extra column */
    cols      = malloc(nproc * sizeof(int));
    col_start = malloc(nproc * sizeof(int));
    for (p = 0; p < nproc; p++) {
        cols[p] = n / nproc + (p < n % nproc ? 1 : 0);
        col_start[p] = (p == 0) ? 0 : col_start[p - 1] + cols[p - 1];
    }
    local_n = cols[me];

    localA  = malloc((size_t)m * (local_n > 0 ? local_n : 1) * sizeof(double));
    local_v = malloc((local_n > 0 ? local_n : 1) * sizeof(double));
    local_w = malloc(m * sizeof(double));
    recv_w  = malloc(m * sizeof(double));            /* buffer to receive in the tree */

    /* ---------------- Start of the time measurement ---------------- */
    MPI_Barrier(MPI_COMM_WORLD);
    t_start = MPI_Wtime();

    /* Process 0 reorders A: the column blocks become contiguous in memory,
       each block stored row-major (m x cols[p]) */
    if (me == 0) {
        Abuf       = malloc((size_t)m * n * sizeof(double));
        sendcounts = malloc(nproc * sizeof(int));
        displs     = malloc(nproc * sizeof(int));
        int pos = 0;
        for (p = 0; p < nproc; p++) {
            sendcounts[p] = m * cols[p];
            displs[p] = pos;
            for (i = 0; i < m; i++)
                for (j = 0; j < cols[p]; j++)
                    Abuf[pos++] = A[i * n + col_start[p] + j];
        }
    }

    /* Send the column blocks of A */
    MPI_Scatterv(Abuf, sendcounts, displs, MPI_DOUBLE,
                 localA, m * local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* Send the corresponding pieces of v */
    MPI_Scatterv(v, cols, col_start, MPI_DOUBLE,
                 local_v, local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* Local computation: partial vector of length m */
    prod_mat_vett(local_w, localA, m, local_n, local_v);

    /* ---------- Sum of the partial vectors: 2nd strategy (tree) ----------
       In the step with distance 'step' (1, 2, 4, ...):
         - if me is a multiple of 2*step, it receives from me+step (if it exists) and adds;
         - otherwise it sends its vector to me-step and stops.
       It also works if p is not a power of 2. */
    for (int step = 1; step < nproc; step *= 2) {
        if (me % (2 * step) == 0) {
            int partner = me + step;
            if (partner < nproc) {
                MPI_Recv(recv_w, m, MPI_DOUBLE, partner, step, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                for (i = 0; i < m; i++)
                    local_w[i] += recv_w[i];
            }
        } else {
            MPI_Send(local_w, m, MPI_DOUBLE, me - step, step, MPI_COMM_WORLD);
            break;   /* this process has already handed over its partial sum */
        }
    }

    /* At the end of the tree, process 0 holds the total sum in local_w */
    if (me == 0)
        for (i = 0; i < m; i++)
            w[i] = local_w[i];

    /* ---------------- End of the time measurement ---------------- */
    t_local = MPI_Wtime() - t_start;
    MPI_Reduce(&t_local, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (n < 11 && m < 11) {
        printf("localA %d (columns %d-%d) = \n", me, col_start[me], col_start[me] + local_n - 1);
        for (i = 0; i < m; i++) {
            for (j = 0; j < local_n; j++) printf("%lf\t", localA[i * local_n + j]);
            printf("\n");
        }
    }

    if (me == 0) {
        if (n < 11 && m < 11) {
            printf("w = \n");
            for (i = 0; i < m; i++) printf("%f ", w[i]);
            printf("\n");
        }
        printf("\nStrategy II (columns, tree sum) | m = %d  n = %d  processes = %d  time = %e s\n",
               m, n, nproc, t_max);
        free(A); free(v); free(w); free(Abuf); free(sendcounts); free(displs);
    }

    free(localA); free(local_v); free(local_w); free(recv_w); free(cols); free(col_start);
    MPI_Finalize();
    return 0;
}