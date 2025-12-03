#include <mpi.h>
#include <opencv2/opencv.hpp>
#include <iostream>

using namespace std;

extern "C" {
    void blurImage_cuda(
        unsigned char *h_in,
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

    int width  = 0;
    int height = 0;
    int chans  = 3;
    int N      = 500;      // max frames to read; actual N set after reading

    int frame_bytes = 0;
    int total_bytes = 0;
    double fps = 30.0;

    unsigned char* big_buffer = NULL;

    // Rank 0 reads video and fills big buffer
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
        if (fps <= 0.0) fps = 30.0;   // fallback

        chans  = 3;
        frame_bytes = width * height * chans;

        total_bytes = N * frame_bytes;
        big_buffer = (unsigned char*)malloc(total_bytes);
        if (!big_buffer) {
            printf("Failed to allocate big_buffer\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }

        cv::Mat frame;
        int idx = 0;
        while (cap.read(frame) && idx < N) {
            memcpy(big_buffer + idx * frame_bytes, frame.data, frame_bytes);
            idx++;
        }
        cap.release();

        // actual number of frames read
        N = idx;
        total_bytes = N * frame_bytes;

        t1 = MPI_Wtime();
        printf("[Rank 0] Read %d frames, time: %.4f seconds\n", N, t1 - t0);
    }

    // Broadcast metadata
    MPI_Bcast(&width,       1, MPI_INT, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(&height,      1, MPI_INT, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(&chans,       1, MPI_INT, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(&frame_bytes, 1, MPI_INT, MASTER, MPI_COMM_WORLD);
    MPI_Bcast(&N,           1, MPI_INT, MASTER, MPI_COMM_WORLD);
    // fps only needed on MASTER for writers, so no need to broadcast

    if (N == 0) {
        if (rank == MASTER) printf("No frames read. Exiting.\n");
        MPI_Finalize();
        return 0;
    }

    // Dynamic work division among ranks
    int chunk = N / size;
    int extra = N % size;

    int my_count  = (rank < extra) ? chunk + 1 : chunk;
    int my_offset = (rank < extra) ? rank * (chunk + 1)
                                   : rank * chunk + extra;

    int my_bytes = my_count * frame_bytes;

    unsigned char* my_input  = (unsigned char*)malloc(my_bytes);
    unsigned char* my_output = (unsigned char*)malloc(my_bytes);

    if (!my_input || !my_output) {
        printf("[Rank %d] Failed to allocate local buffers\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

    // Prepare Scatterv parameters (only on MASTER)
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

    // Scatter frames to all ranks
    t0 = MPI_Wtime();
    MPI_Scatterv(
        big_buffer, send_counts, displs, MPI_UNSIGNED_CHAR,
        my_input,   my_bytes,           MPI_UNSIGNED_CHAR,
        MASTER, MPI_COMM_WORLD
    );
    t1 = MPI_Wtime();
    if (rank == MASTER)
        printf("[Rank 0] Scatter time: %.4f seconds\n", t1 - t0);

    // Each rank: blur its frames on GPU
    t0 = MPI_Wtime();
    for (int i = 0; i < my_count; i++) {
        unsigned char* fin  = my_input  + i * frame_bytes;
        unsigned char* fout = my_output + i * frame_bytes;

        int bx = 16, by = 16;
        int gx = (width  + bx - 1) / bx;
        int gy = (height + by - 1) / by;

        blurImage_cuda(
            fin, fout,
            width, height, chans,
            gx, gy, bx, by
        );
    }
    t1 = MPI_Wtime();
    printf("[Rank %d] GPU blur time: %.4f seconds\n", rank, t1 - t0);

    // Gather blurred frames back to MASTER
    t0 = MPI_Wtime();
    MPI_Gatherv(
        my_output, my_bytes, MPI_UNSIGNED_CHAR,
        big_buffer, send_counts, displs, MPI_UNSIGNED_CHAR,
        MASTER, MPI_COMM_WORLD
    );
    t1 = MPI_Wtime();
    if (rank == MASTER)
        printf("[Rank 0] Gather time: %.4f seconds\n", t1 - t0);

    // MASTER writes blurred video + motion mask video
    if (rank == MASTER) {
        // --- Write blurred video ---
        t0 = MPI_Wtime();

        cv::VideoWriter w(
            out_name,
            cv::VideoWriter::fourcc('M','J','P','G'),
            fps,
            cv::Size(width, height)
        );

        if (!w.isOpened()) {
            printf("Cannot open output blur video file\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }

        for (int i = 0; i < N; i++) {
            unsigned char* src = big_buffer + i * frame_bytes;
            cv::Mat f(height, width, CV_8UC3, src);
            w.write(f);
        }
        w.release();

        t1 = MPI_Wtime();
        printf("[Rank 0] Blurred video write time: %.4f seconds\n", t1 - t0);

        // --- Build and write MOTION MASK video (CPU POC) ---
        t0 = MPI_Wtime();

        cv::VideoWriter motion_w(
            "motion_mask.avi",
            cv::VideoWriter::fourcc('M','J','P','G'),
            fps,
            cv::Size(width, height),
            false   // false → grayscale video
        );

        if (!motion_w.isOpened()) {
            printf("Cannot open motion_mask.avi for writing\n");
            // not fatal for blur, so we don't abort
        } else {
            cv::Mat prev_gray, curr_gray, diff, mask;

            for (int i = 0; i < N; i++) {
                unsigned char* src = big_buffer + i * frame_bytes;
                cv::Mat curr_color(height, width, CV_8UC3, src);

                cv::cvtColor(curr_color, curr_gray, cv::COLOR_BGR2GRAY);

                if (i == 0) {
                    // first frame: no previous → all black
                    mask = cv::Mat::zeros(height, width, CV_8UC1);
                } else {
                    cv::absdiff(curr_gray, prev_gray, diff);

                    cv::GaussianBlur(diff, diff, cv::Size(5,5), 0);

                    // threshold to highlight strong motion
                    cv::threshold(diff, mask, 10, 255, cv::THRESH_BINARY);

                    static cv::Mat kernel = cv::getStructuringElement(
                        cv::MORPH_ELLIPSE,
                        cv::Size(5,5)
                    );

                    // close small gaps (dilation then erosion)
                    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);

                    // make them a bit thicker
                    cv::dilate(mask, mask, kernel, cv::Point(-1,-1), 1);


                    // optional denoising / smoothing
                    // cv::medianBlur(mask, mask, 3);
                }

                motion_w.write(mask);
                prev_gray = curr_gray.clone();
            }

            motion_w.release();
        }

        t1 = MPI_Wtime();
        printf("[Rank 0] Motion mask build+write time: %.4f seconds\n", t1 - t0);
    }

    // Cleanup
    free(my_input);
    free(my_output);

    if (rank == MASTER) {
        free(big_buffer);
        free(send_counts);
        free(displs);

        double end_time = MPI_Wtime();
        printf("Total program time: %.4f seconds\n", end_time - start_time);
    }

    MPI_Finalize();
    return 0;
}

