#include <mpi.h>
#include <opencv2/opencv.hpp>
#include <iostream>
using namespace std;

extern "C" {
    void motion_blur_cuda(
        unsigned char *h_prev,
        unsigned char *h_curr,
        unsigned char *h_out,
        int width,
        int height,
        int chans,
        int gx_dim,
        int gy_dim,
        int bx_dim,
        int by_dim
    );
}

#define MASTER 0

int main(int argc, char** argv) 
{
    MPI_Init(&argc, &argv);

    double start_time = MPI_Wtime();
    double t0, t1;

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 3) {
        if (rank == MASTER)
            printf("Usage: %s <input> <output>\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    const char* in_name  = argv[1];
    const char* out_name = argv[2];

    int width=0, height=0, chans=3, N=345;
    int frame_bytes=0, total_bytes=0;
    double fps = 30;

    unsigned char* big_buffer = NULL;

    // Rank 0 reads frames into big buffer
    if (rank == MASTER) {

        t0 = MPI_Wtime();

        cv::VideoCapture cap(in_name);
        if (!cap.isOpened()) {
            printf("Cannot open input video\n");
            MPI_Finalize();
            return 1;
        }

        width  = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
        height = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
        chans  = 3;
        double fps = cap.get(cv::CAP_PROP_FPS);
        if (fps <= 0) fps = 30;  // fallback


        frame_bytes = width * height * chans;
        total_bytes = N * frame_bytes;

        big_buffer = (unsigned char*)malloc(total_bytes);

        cv::Mat frame;
        int idx = 0;
        while (cap.read(frame) && idx < N) {
            memcpy(big_buffer + idx * frame_bytes, frame.data, frame_bytes);
            idx++;
        }
        cap.release();

        t1 = MPI_Wtime();
        printf("[Rank 0] Read time: %.4f seconds\n", t1 - t0);
    }

    // Broadcast metadata
    MPI_Bcast(&width, 1, MPI_INT, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(&chans, 1, MPI_INT, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(&frame_bytes, 1, MPI_INT, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(&N, 1, MPI_INT, MASTER, MPI_COMM_WORLD);

    // Dynamic work division
    int chunk = N / size;
    int extra = N % size;

    int my_count  = (rank < extra) ? chunk + 1 : chunk;
    int my_offset = (rank < extra) ? rank*(chunk+1)
                                   : rank*chunk + extra;

    int my_bytes = my_count * frame_bytes;

    unsigned char* my_input  = (unsigned char*)malloc(my_bytes);
    unsigned char* my_output = (unsigned char*)malloc(my_bytes);

    int* send_counts = NULL;
    int* displs      = NULL;

    if (rank == MASTER) {
        send_counts = (int*)malloc(size * sizeof(int));
        displs      = (int*)malloc(size * sizeof(int));

        int offs = 0;
        for (int r = 0; r < size; r++) {
            int cnt = (r < extra) ? chunk + 1 : chunk;
            send_counts[r] = cnt * frame_bytes;
            displs[r]      = offs;
            offs          += cnt * frame_bytes;
        }
    }

    // Scatter frames
    t0 = MPI_Wtime();
    MPI_Scatterv(
        big_buffer, send_counts, displs, MPI_UNSIGNED_CHAR,
        my_input,    my_bytes,            MPI_UNSIGNED_CHAR,
        MASTER, MPI_COMM_WORLD
    );
    t1 = MPI_Wtime();
    if (rank == MASTER)
        printf("[Rank 0] Scatter time: %.4f seconds\n", t1 - t0);

    // GPU motion mask processing
    t0 = MPI_Wtime();

    for (int i = 1; i < my_count; i++) {
        unsigned char* prev = my_input  + (i-1) * frame_bytes;
        unsigned char* curr = my_input  +  i    * frame_bytes;
        unsigned char* fout = my_output +  i    * frame_bytes;

        int bx = 16, by = 16;
        int gx = (width  + bx - 1) / bx;
        int gy = (height + by - 1) / by;

        motion_blur_cuda(prev, curr, fout,
                         width, height, chans,
                         gx, gy, bx, by);
    }

    t1 = MPI_Wtime();
    printf("[Rank %d] GPU motion time: %.4f seconds\n", rank, t1 - t0);

    // Gather output
    t0 = MPI_Wtime();
    MPI_Gatherv(
        my_output, my_bytes, MPI_UNSIGNED_CHAR,
        big_buffer, send_counts, displs, MPI_UNSIGNED_CHAR,
        MASTER, MPI_COMM_WORLD
    );
    t1 = MPI_Wtime();
    if (rank == MASTER)
        printf("[Rank 0] Gather time: %.4f seconds\n", t1 - t0);

    // Rank 0 writes output video
    if (rank == MASTER) {

        t0 = MPI_Wtime();

        cv::VideoWriter w(
            out_name,
            cv::VideoWriter::fourcc('M','J','P','G'),
            fps,
            cv::Size(width,height),
            false  // GRAYSCALE
        );

        if (!w.isOpened()) {
            printf("Cannot open output file\n");
            MPI_Finalize();
            return 1;
        }

        for (int i = 0; i < N; i++) {
            unsigned char* src = big_buffer + i * frame_bytes;

            cv::Mat f(height, width, CV_8UC1, src);
            w.write(f);
        }

        w.release();

        t1 = MPI_Wtime();
        printf("[Rank 0] Write time: %.4f seconds\n", t1 - t0);
    }

    // Cleanup
    free(my_input);
    free(my_output);

    if (rank == MASTER) {
        free(big_buffer);
        free(send_counts);
        free(displs);
    }

    if (rank == MASTER) {
        double end_time = MPI_Wtime();
        printf("Total program time: %.4f seconds\n", end_time - start_time);
    }

    MPI_Finalize();
    return 0;
}

