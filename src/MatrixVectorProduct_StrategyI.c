/*
 * Parallel matrix-vector product in C-MPI
 * Strategy I: ROW blocks
 *
 * When run, it asks for m (rows) and n (columns) from the keyboard.
 * At the end it prints the execution time (the maximum over all processes).
 * It also works if m is not divisible by the number of processes.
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
    int m = 0, n = 0;     /* matrix dimensions         */
    int local_m;          /* rows assigned to this process   */
    int i, j, p;
    double *A = NULL, *v = NULL, *w = NULL;
    double *localA, *local_w;
    int *rows, *sendcounts, *displs, *recvdispls;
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

    /* Row distribution: the first m % nproc processes get one extra row */
    rows       = malloc(nproc * sizeof(int));
    sendcounts = malloc(nproc * sizeof(int));
    displs     = malloc(nproc * sizeof(int));
    recvdispls = malloc(nproc * sizeof(int));
    for (p = 0; p < nproc; p++) {
        rows[p] = m / nproc + (p < m % nproc ? 1 : 0);
        recvdispls[p] = (p == 0) ? 0 : recvdispls[p - 1] + rows[p - 1];
        sendcounts[p] = rows[p] * n;
        displs[p] = recvdispls[p] * n;
    }
    local_m = rows[me];

    if (me != 0)
        v = malloc(n * sizeof(double));
    localA  = malloc((size_t)(local_m > 0 ? local_m : 1) * n * sizeof(double));
    local_w = malloc((local_m > 0 ? local_m : 1) * sizeof(double));

    /* ---------------- Start of the time measurement ---------------- */
    MPI_Barrier(MPI_COMM_WORLD);
    t_start = MPI_Wtime();

    /* Send the whole v to everyone */
    MPI_Bcast(v, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* Send the row blocks of A */
    MPI_Scatterv(A, sendcounts, displs, MPI_DOUBLE,
                 localA, local_m * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* Local computation */
    prod_mat_vett(local_w, localA, local_m, n, v);

    /* Process 0 gathers the partial results */
    MPI_Gatherv(local_w, local_m, MPI_DOUBLE,
                w, rows, recvdispls, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* ---------------- End of the time measurement ---------------- */
    t_local = MPI_Wtime() - t_start;
    MPI_Reduce(&t_local, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (n < 11 && m < 11) {
        printf("localA %d = \n", me);
        for (i = 0; i < local_m; i++) {
            for (j = 0; j < n; j++) printf("%lf\t", localA[i * n + j]);
            printf("\n");
        }
    }

    if (me == 0) {
        if (n < 11 && m < 11) {
            printf("w = \n");
            for (i = 0; i < m; i++) printf("%f ", w[i]);
            printf("\n");
        }
        printf("\nStrategy I (rows) | m = %d  n = %d  processes = %d  time = %e s\n",
               m, n, nproc, t_max);
        free(A); free(w);
    }

    free(v); free(localA); free(local_w);
    free(rows); free(sendcounts); free(displs); free(recvdispls);
    MPI_Finalize();
    return 0;
}