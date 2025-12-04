#include <mpi.h>
#include <opencv2/opencv.hpp>
#include <iostream>

using namespace std;

#define MASTER 0

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    double start_time = MPI_Wtime();
    double t0, t1;

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 2) {
        if (rank == MASTER)
            printf("Usage: %s <input_video>\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    const char* in_name = argv[1];

    int width = 0, height = 0, chans = 3;
    int N = 500;
    int frame_bytes = 0;
    int total_bytes = 0;
    double fps = 30.0;

    unsigned char* big_buffer = NULL;

    // -------------------------
    // Rank 0 reads video
    // -------------------------
    if (rank == MASTER) {
        t0 = MPI_Wtime();

        cv::VideoCapture cap(in_name);
        if (!cap.isOpened()) {
            printf("Cannot open input video\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }

        width  = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
        height = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
        fps    = cap.get(cv::CAP_PROP_FPS);
        if (fps <= 0.0) fps = 30.0;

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

        N = idx;
        total_bytes = N * frame_bytes;

        t1 = MPI_Wtime();
        printf("[Rank 0] Read %d frames, time: %.4f sec\n", N, t1 - t0);
    }

    // Broadcast metadata
    MPI_Bcast(&width,       1, MPI_INT, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(&height,      1, MPI_INT, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(&chans,       1, MPI_INT, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(&frame_bytes, 1, MPI_INT, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(&N,           1, MPI_INT, MASTER, MPI_COMM_WORLD);

    if (N == 0) {
        if (rank == MASTER) printf("No frames read.\n");
        MPI_Finalize();
        return 0;
    }

    // Work split
    int chunk = N / size;
    int extra = N % size;

    int my_count  = (rank < extra) ? chunk + 1 : chunk;
    int my_offset = (rank < extra) ? rank * (chunk + 1)
                                   : rank * chunk + extra;

    int my_bytes = my_count * frame_bytes;

    unsigned char* my_frames = (unsigned char*)malloc(my_bytes);

    // Scatter to workers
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

    MPI_Scatterv(
        big_buffer, send_counts, displs, MPI_UNSIGNED_CHAR,
        my_frames,  my_bytes,            MPI_UNSIGNED_CHAR,
        MASTER, MPI_COMM_WORLD
    );

    // Workers do nothing – no blur, no CUDA  
    // (Frames stay unchanged.)

    // Gather back to MASTER
    MPI_Gatherv(
        my_frames, my_bytes, MPI_UNSIGNED_CHAR,
        big_buffer, send_counts, displs, MPI_UNSIGNED_CHAR,
        MASTER, MPI_COMM_WORLD
    );

    // -------------------------
    // Rank 0 computes motion mask only
    // -------------------------
    if (rank == MASTER) {

        cv::VideoWriter motion_w(
            "motion_mask.avi",
            cv::VideoWriter::fourcc('M','J','P','G'),
            fps,
            cv::Size(width, height),
            false
        );

        if (!motion_w.isOpened()) {
            printf("Cannot open motion_mask.avi\n");
        } else {
            cv::Mat prev_gray, curr_gray, diff, mask;

            for (int i = 0; i < N; i++) {
                unsigned char* src = big_buffer + i * frame_bytes;
                cv::Mat frame(height, width, CV_8UC3, src);

                cv::cvtColor(frame, curr_gray, cv::COLOR_BGR2GRAY);

                if (i == 0) {
                    mask = cv::Mat::zeros(height, width, CV_8UC1);
                } else {
                    cv::absdiff(curr_gray, prev_gray, diff);

                    // LOWER threshold = worse, ghosty
                    cv::threshold(diff, mask, 7, 255, cv::THRESH_BINARY);

                    // THICK blobs
                    static cv::Mat kernel = cv::getStructuringElement(
                        cv::MORPH_ELLIPSE, cv::Size(9,9)
                    );

                    // FILL HOLES
                    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);

                    // MAKE BLOBS THICK AND GHOSTY
                    cv::dilate(mask, mask, kernel);
                    cv::dilate(mask, mask, kernel);

                }

                motion_w.write(mask);
                prev_gray = curr_gray.clone();
            }

            motion_w.release();
        }
    }

    // Cleanup
    free(my_frames);
    if (rank == MASTER) {
        free(big_buffer);
        free(send_counts);
        free(displs);

        double end = MPI_Wtime();
        printf("Total time: %.4f sec\n", end - start_time);
    }

    MPI_Finalize();
    return 0;
}

