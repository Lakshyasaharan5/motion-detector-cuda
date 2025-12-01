#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <opencv2/opencv.hpp>

void blurImage(const cv::Mat& input, cv::Mat& output)
{
    int width  = input.cols;
    int height = input.rows;
    int chans  = input.channels();

    output.create(height, width, input.type());

    const int k = 5;
    const float kv = 1.0f / 121.0f;

    unsigned char* in  = input.data;
    unsigned char* out = output.data;
    int stride = width * chans;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {

            int idx = y * stride + x * chans;

            // border: just copy
            if (y < k || y >= height - k || x < k || x >= width - k) {
                for (int c = 0; c < chans; ++c)
                    out[idx + c] = in[idx + c];
                continue;
            }

            float sum0 = 0, sum1 = 0, sum2 = 0;

            for (int dy = -k; dy <= k; ++dy) {
                int row = (y + dy) * stride;
                for (int dx = -k; dx <= k; ++dx) {
                    int p = row + (x + dx) * chans;

                    sum0 += in[p + 0] * kv;
                    sum1 += in[p + 1] * kv;
                    sum2 += in[p + 2] * kv;
                }
            }

            out[idx + 0] = (unsigned char)sum0;
            out[idx + 1] = (unsigned char)sum1;
            out[idx + 2] = (unsigned char)sum2;
        }
    }
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    printf("Rank %d alive on host %s\n", rank, getenv("HOSTNAME"));
fflush(stdout);


    if (rank == 0) {
        printf("MPI blur starting with %d ranks\n", size);
        fflush(stdout);
    }

    if (argc < 3) {
        if (rank == 0) {
            printf("Usage: %s <input> <output>\n", argv[0]);
            fflush(stdout);
        }
        MPI_Finalize();
        return 1;
    }

    const char* in_name  = argv[1];
    const char* out_name = argv[2];

    int width = 0, height = 0, chans = 0;
    int frame_bytes = 0;
    int N = 60; // target maximum frames
    double fps = 30.0;

    unsigned char* big_buffer = NULL;  // only rank 0 allocates

    if (rank == 0) {
        cv::VideoCapture cap(in_name);
        if (!cap.isOpened()) {
            printf("Error opening video\n");
            fflush(stdout);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        fps    = cap.get(cv::CAP_PROP_FPS);
        width  = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
        height = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);

        cv::Mat frame;
        if (!cap.read(frame)) {
            printf("Could not read first frame\n");
            fflush(stdout);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        chans = frame.channels();
        if (!frame.isContinuous() || chans != 3) {
            printf("Unexpected frame layout: continuous=%d chans=%d\n",
                   frame.isContinuous(), chans);
            fflush(stdout);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        frame_bytes = (int)(frame.total() * frame.elemSize());

        int idx = 0;
        big_buffer = (unsigned char*)malloc((size_t)N * frame_bytes);
        memcpy(big_buffer + idx * frame_bytes, frame.data, frame_bytes);
        idx++;

        while (idx < N && cap.read(frame)) {
            memcpy(big_buffer + idx * frame_bytes, frame.data, frame_bytes);
            idx++;
        }
        cap.release();

        N = idx; // actual frames
        printf("Rank 0: actually read %d frames, each %d bytes\n", N, frame_bytes);
        fflush(stdout);

        if (N == 0) {
            printf("No frames read, exiting.\n");
            fflush(stdout);
            free(big_buffer);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // Broadcast metadata
    MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&chans, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&frame_bytes, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&fps, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (N == 0) {
        if (rank == 0) {
            printf("N==0 on all ranks, exiting.\n");
            fflush(stdout);
        }
        MPI_Finalize();
        return 0;
    }

    // Compute chunk sizes for frames (some ranks may get +1)
    int chunk = N / size;
    int extra = N % size;

    int my_count  = (rank < extra) ? (chunk + 1) : chunk;
    int my_offset = (rank < extra) ? rank * (chunk + 1)
                                   : rank * chunk + extra;

    int my_bytes = my_count * frame_bytes;

    printf("Rank %d: N=%d width=%d height=%d chans=%d frame_bytes=%d\n",
           rank, N, width, height, chans, frame_bytes);
    printf("Rank %d: my_count=%d my_offset=%d my_bytes=%d\n",
           rank, my_count, my_offset, my_bytes);
    fflush(stdout);

    unsigned char* my_input  = NULL;
    unsigned char* my_output = NULL;

    if (my_bytes > 0) {
        my_input  = (unsigned char*)malloc((size_t)my_bytes);
        my_output = (unsigned char*)malloc((size_t)my_bytes);
    }

    int* send_counts = NULL;
    int* displs      = NULL;

    if (rank == 0) {
        send_counts = (int*)malloc(size * sizeof(int));
        displs      = (int*)malloc(size * sizeof(int));

        int offset_bytes = 0;
        int total_send   = 0;
        for (int r = 0; r < size; r++) {
            int cnt = (r < extra) ? (chunk + 1) : chunk;
            send_counts[r] = cnt * frame_bytes;
            displs[r]      = offset_bytes;
            offset_bytes  += send_counts[r];
            total_send    += send_counts[r];
        }
        printf("Rank 0: total_send=%d expected=%d\n", total_send, N * frame_bytes);
        for (int r = 0; r < size; r++) {
            printf("Rank 0: send_counts[%d]=%d displs[%d]=%d\n",
                   r, send_counts[r], r, displs[r]);
        }
        fflush(stdout);
    }

    // Scatter frames
    if (rank == 0) {
        printf("Rank 0: entering Scatterv\n");
        fflush(stdout);
    }
    MPI_Scatterv(big_buffer,
                 send_counts, displs, MPI_UNSIGNED_CHAR,
                 my_input,
                 my_bytes, MPI_UNSIGNED_CHAR,
                 0, MPI_COMM_WORLD);
    printf("Rank %d: finished Scatterv\n", rank);
    fflush(stdout);

    // Each rank blurs its frames
    for (int i = 0; i < my_count; i++) {
        unsigned char* src = my_input  + (size_t)i * frame_bytes;
        unsigned char* dst = my_output + (size_t)i * frame_bytes;

        cv::Mat in (height, width, CV_8UC3, src);
        cv::Mat out(height, width, CV_8UC3, dst);

        blurImage(in, out);

        if (i % 10 == 0) {
            printf("Rank %d processed local frame %d\n", rank, i);
            fflush(stdout);
        }
    }

    // Gather results
    if (rank == 0) {
        printf("Rank 0: entering Gatherv\n");
        fflush(stdout);
    }
    MPI_Gatherv(my_output,
                my_bytes, MPI_UNSIGNED_CHAR,
                big_buffer,
                send_counts, displs, MPI_UNSIGNED_CHAR,
                0, MPI_COMM_WORLD);
    printf("Rank %d: finished Gatherv\n", rank);
    fflush(stdout);

    if (rank == 0) {
        cv::VideoWriter writer(out_name,
                               cv::VideoWriter::fourcc('M','J','P','G'),
                               fps > 0 ? fps : 30,
                               cv::Size(width, height));
        if (!writer.isOpened()) {
            printf("Cannot open output video\n");
            fflush(stdout);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        for (int i = 0; i < N; i++) {
            unsigned char* src = big_buffer + (size_t)i * frame_bytes;
            cv::Mat f(height, width, CV_8UC3, src);
            writer.write(f);
        }
        writer.release();
        printf("Rank 0: wrote %d frames to %s\n", N, out_name);
        fflush(stdout);
    }

    if (my_input)  free(my_input);
    if (my_output) free(my_output);
    if (rank == 0) {
        free(big_buffer);
        free(send_counts);
        free(displs);
    }

    MPI_Finalize();
    return 0;
}

