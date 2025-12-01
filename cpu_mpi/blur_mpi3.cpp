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

    const int k  = 5;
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

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (rank == 0) {
        printf("MPI blur starting with %d ranks\n", size);
        fflush(stdout);
    }

    if (argc < 3) {
        if (rank == 0) printf("Usage: %s <input> <output>\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    const char* in_name  = argv[1];
    const char* out_name = argv[2];

    int width = 0, height = 0, chans = 0;
    int frame_bytes = 0;
    int N = 60;          // target frames to process (will clamp to real count)
    double fps = 30.0;

    unsigned char* all_frames = NULL; // only rank 0 allocates

    if (rank == 0) {
        cv::VideoCapture cap(in_name);
        if (!cap.isOpened()) {
            printf("Error opening video: %s\n", in_name);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        fps    = cap.get(cv::CAP_PROP_FPS);
        width  = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
        height = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);

        cv::Mat frame;
        if (!cap.read(frame)) {
            printf("Could not read first frame\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        chans = frame.channels();
        if (!frame.isContinuous() || chans != 3) {
            printf("Unexpected frame layout: continuous=%d chans=%d\n",
                   frame.isContinuous(), chans);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        frame_bytes = (int)(frame.total() * frame.elemSize());

        // Read up to N frames, including the one already read
        std::vector<unsigned char> tmp;
        tmp.resize((size_t)N * frame_bytes);

        int idx = 0;
        memcpy(tmp.data() + (size_t)idx * frame_bytes, frame.data, frame_bytes);
        idx++;

        while (idx < N && cap.read(frame)) {
            memcpy(tmp.data() + (size_t)idx * frame_bytes, frame.data, frame_bytes);
            idx++;
        }
        cap.release();

        N = idx; // actual frames read
        printf("Rank 0: actually read %d frames, each %d bytes\n", N, frame_bytes);
        fflush(stdout);

        // Make N divisible by size for simple MPI_Scatter/MPI_Gather
        int rem = N % size;
        if (rem != 0) {
            int newN = N - rem;
            printf("Rank 0: truncating N from %d to %d so it divides by size=%d\n",
                   N, newN, size);
            fflush(stdout);
            N = newN;
        }

        if (N == 0) {
            printf("Not enough frames to distribute across %d ranks, exiting.\n", size);
            fflush(stdout);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        all_frames = (unsigned char*)malloc((size_t)N * frame_bytes);
        memcpy(all_frames, tmp.data(), (size_t)N * frame_bytes);
    }

    // Broadcast metadata
    MPI_Bcast(&width,       1, MPI_INT,    0, MPI_COMM_WORLD);
    MPI_Bcast(&height,      1, MPI_INT,    0, MPI_COMM_WORLD);
    MPI_Bcast(&chans,       1, MPI_INT,    0, MPI_COMM_WORLD);
    MPI_Bcast(&frame_bytes, 1, MPI_INT,    0, MPI_COMM_WORLD);
    MPI_Bcast(&N,           1, MPI_INT,    0, MPI_COMM_WORLD);
    MPI_Bcast(&fps,         1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (N == 0) {
        if (rank == 0) {
            printf("No frames after truncation; exiting.\n");
            fflush(stdout);
        }
        MPI_Finalize();
        return 0;
    }

    int frames_per_rank = N / size; // now exact
    int my_frames       = frames_per_rank;
    int my_bytes        = my_frames * frame_bytes;

    if (rank == 0) {
        printf("Using N=%d frames, frames_per_rank=%d\n", N, frames_per_rank);
        fflush(stdout);
    }

    unsigned char* my_input  = (unsigned char*)malloc((size_t)my_bytes);
    unsigned char* my_output = (unsigned char*)malloc((size_t)my_bytes);

    // Simple Scatter: equal bytes for every rank
    MPI_Scatter(all_frames, my_bytes, MPI_UNSIGNED_CHAR,
                my_input,   my_bytes, MPI_UNSIGNED_CHAR,
                0, MPI_COMM_WORLD);

    // Each rank blurs its own frames
    for (int i = 0; i < my_frames; i++) {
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

    // Gather results back to root
    MPI_Gather(my_output, my_bytes, MPI_UNSIGNED_CHAR,
               all_frames, my_bytes, MPI_UNSIGNED_CHAR,
               0, MPI_COMM_WORLD);

    if (rank == 0) {
        cv::VideoWriter writer(out_name,
                               cv::VideoWriter::fourcc('M','J','P','G'),
                               fps > 0 ? fps : 30,
                               cv::Size(width, height));
        if (!writer.isOpened()) {
            printf("Cannot open output video: %s\n", out_name);
            fflush(stdout);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        for (int i = 0; i < N; i++) {
            unsigned char* src = all_frames + (size_t)i * frame_bytes;
            cv::Mat f(height, width, CV_8UC3, src);
            writer.write(f);
        }
        writer.release();
        printf("Rank 0: Wrote %d frames to %s\n", N, out_name);
        fflush(stdout);
    }

    free(my_input);
    free(my_output);
    if (rank == 0) {
        free(all_frames);
    }

    MPI_Finalize();
    return 0;
}

