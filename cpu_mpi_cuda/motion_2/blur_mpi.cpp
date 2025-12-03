#include <mpi.h>
#include <opencv2/opencv.hpp>
#include <iostream>
using namespace std;

extern "C" {
    void motion_blur_cuda(
        unsigned char* h_prev,
        unsigned char* h_curr,
        unsigned char* h_out,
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

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 3) {
        if (rank == MASTER)
            printf("Usage: %s <input_video> <output_video>\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    const char* in_name  = argv[1];
    const char* out_name = argv[2];

    int width=0, height=0, chans=3, N=570;
    int frame_bytes=0, total_bytes=0;

    unsigned char* big_buffer = nullptr;

    /////////////////////////////////
    // MASTER: READ VIDEO
    /////////////////////////////////

    if (rank == MASTER) {
        cv::VideoCapture cap(in_name);
        if (!cap.isOpened()) {
            printf("Error: cannot open input video\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        width  = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
        height = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
        chans  = 3;

        frame_bytes = width * height * chans;
        total_bytes = N * frame_bytes;

        big_buffer = (unsigned char*)malloc(total_bytes);

        cv::Mat frame, safe;
        for (int i = 0; i < N; i++) {
            if (!cap.read(frame) || frame.empty()) {
                printf("[Master] Frame %d empty, stopping early.\n", i);
                N = i;
                break;
            }
            if (frame.channels() != 3)
                cv::cvtColor(frame, safe, cv::COLOR_BGR2RGB);
            else
                safe = frame;

            memcpy(big_buffer + i*frame_bytes, safe.data, frame_bytes);
        }

        cap.release();
    }

    ///////////////////////////////////////////
    // BROADCAST METADATA
    ///////////////////////////////////////////

    MPI_Bcast(&width, 1, MPI_INT, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(&chans, 1, MPI_INT, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(&frame_bytes, 1, MPI_INT, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(&N, 1, MPI_INT, MASTER, MPI_COMM_WORLD);

    ///////////////////////////////////////////
    // SPLIT WORK
    ///////////////////////////////////////////

    int chunk = N / size;
    int extra = N % size;

    int my_count  = (rank < extra ? chunk+1 : chunk);
    int my_offset = (rank < extra ? rank*(chunk+1)
                                  : rank*chunk + extra);

    int my_bytes = my_count * frame_bytes;

    unsigned char* my_in  = (unsigned char*)malloc(my_bytes);
    unsigned char* my_out = (unsigned char*)malloc(my_bytes);

    int* send_counts = nullptr;
    int* displs      = nullptr;

    if (rank == MASTER) {
        send_counts = (int*)malloc(size * sizeof(int));
        displs      = (int*)malloc(size * sizeof(int));

        int offset = 0;
        for (int r = 0; r < size; r++) {
            int cnt = (r < extra ? chunk+1 : chunk);
            send_counts[r] = cnt * frame_bytes;
            displs[r]      = offset;
            offset        += cnt * frame_bytes;
        }
    }

    ///////////////////////////////////////////
    // SCATTER FRAMES
    ///////////////////////////////////////////

    MPI_Scatterv(
        big_buffer, send_counts, displs, MPI_UNSIGNED_CHAR,
        my_in,      my_bytes,               MPI_UNSIGNED_CHAR,
        MASTER, MPI_COMM_WORLD
    );

    ///////////////////////////////////////////
    // GPU PROCESSING
    ///////////////////////////////////////////

    for (int i = 1; i < my_count; i++)
    {
        unsigned char* prev = my_in + (i-1)*frame_bytes;
        unsigned char* curr = my_in + i*frame_bytes;
        unsigned char* out  = my_out + i*frame_bytes;

        int bx=16, by=16;
        int gx = (width  + bx - 1)/bx;
        int gy = (height + by - 1)/by;

        motion_blur_cuda(
            prev, curr, out,
            width, height, chans,
            gx, gy, bx, by
        );
    }

    ///////////////////////////////////////////
    // GATHER OUTPUT
    ///////////////////////////////////////////

    MPI_Gatherv(
        my_out, my_bytes, MPI_UNSIGNED_CHAR,
        big_buffer, send_counts, displs, MPI_UNSIGNED_CHAR,
        MASTER, MPI_COMM_WORLD
    );

    ///////////////////////////////////////////
    // WRITE OUTPUT VIDEO
    ///////////////////////////////////////////

    if (rank == MASTER)
    {
        cv::VideoWriter w(
            out_name,
            cv::VideoWriter::fourcc('M','J','P','G'),
            30,
            cv::Size(width, height)
        );

        if (!w.isOpened()) {
            printf("Cannot open output writer\n");
            MPI_Abort(MPI_COMM_WORLD, 2);
        }

        for (int i = 0; i < N; i++) {
            unsigned char* src = big_buffer + i*frame_bytes;
            cv::Mat f(height, width, CV_8UC3, src);
            w.write(f);
        }

        w.release();
        printf("Output written: %s\n", out_name);
    }

    free(my_in);
    free(my_out);

    if (rank == MASTER) {
        free(big_buffer);
        free(send_counts);
        free(displs);
    }

    MPI_Finalize();
    return 0;
}

