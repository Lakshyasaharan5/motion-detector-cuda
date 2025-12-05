#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <opencv2/opencv.hpp>

//
// Same blur function as CPU version
//
void blurFrame(const cv::Mat& input, cv::Mat& output)
{
    int width  = input.cols;
    int height = input.rows;
    int chans  = input.channels();

    output.create(height, width, input.type());

    const int k  = 10;
    const float kv = 1.0f / 441.0f;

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

//
// MPI version of blur processing
//
int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 3) {
        if (rank == 0)
            printf("Usage: %s <input_video> <output_video>\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    const char* in_name  = argv[1];
    const char* out_name = argv[2];

    int width=0, height=0, chans=3;
    int frame_bytes=0, total_bytes=0;
    int N = 6;  
    double fps = 30.0;

    unsigned char* big_buffer = NULL;

    //
    // Rank 0 loads N frames (same as CPU version)
    //
    if (rank == 0) {

        cv::VideoCapture cap(in_name);
        if (!cap.isOpened()) {
            printf("Error opening video\n");
            MPI_Finalize();
            return 1;
        }

        width  = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
        height = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
        fps    = cap.get(cv::CAP_PROP_FPS);
        if (fps <= 0) fps = 30;

        frame_bytes = width * height * chans;
        total_bytes = N * frame_bytes;

        big_buffer = (unsigned char*)malloc(total_bytes);

        cv::Mat frame;
        int idx = 0;

        while (cap.read(frame) && idx < N) {
            memcpy(big_buffer + idx * frame_bytes, frame.data, frame_bytes);
            idx++;
        }

        N = idx; 
        total_bytes = N * frame_bytes;
        cap.release();

        printf("Rank 0: Loaded %d frames\n", N);
    }

    //
    // Broadcast metadata
    //
    MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&height,1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&chans, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&frame_bytes,1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);

    //
    // Calculate my chunk
    //
    int chunk = N / size;
    int extra = N % size;

    int my_count  = (rank < extra ? chunk+1 : chunk);
    int my_offset = (rank < extra ? rank*(chunk+1)
                                  : rank*chunk + extra);

    int my_bytes = my_count * frame_bytes;

    unsigned char* my_input  = (unsigned char*)malloc(my_bytes);
    unsigned char* my_output = (unsigned char*)malloc(my_bytes);

    //
    // Prepare scatter offsets on rank 0
    //
    int* send_counts = NULL;
    int* displs      = NULL;

    if (rank == 0) {
        send_counts = (int*)malloc(size * sizeof(int));
        displs      = (int*)malloc(size * sizeof(int));

        int offset = 0;
        for (int r=0; r<size; r++) {
            int cnt = (r < extra ? chunk+1 : chunk);
            send_counts[r] = cnt * frame_bytes;
            displs[r]      = offset;
            offset        += cnt * frame_bytes;
        }
    }

    //
    // Scatter frames
    //
    MPI_Scatterv(big_buffer, send_counts, displs, MPI_UNSIGNED_CHAR,
                 my_input, my_bytes, MPI_UNSIGNED_CHAR,
                 0, MPI_COMM_WORLD);

    //
    // Each rank blurs its own batch of frames (same function as CPU)
    //
    for (int i = 0; i < my_count; i++) {

        unsigned char* src = my_input  + i * frame_bytes;
        unsigned char* dst = my_output + i * frame_bytes;

        cv::Mat in (height, width, CV_8UC3, src);
        cv::Mat out(height, width, CV_8UC3, dst);

        blurFrame(in, out);   // SAME as CPU version

        if (i % 2 == 0)
            printf("Rank %d processed frame %d\n", rank, my_offset + i);
    }

    //
    // Gather results
    //
    MPI_Gatherv(my_output, my_bytes, MPI_UNSIGNED_CHAR,
                big_buffer, send_counts, displs, MPI_UNSIGNED_CHAR,
                0, MPI_COMM_WORLD);

    //
    // Rank 0 writes output video
    //
    if (rank == 0) {
        cv::VideoWriter writer(
            out_name,
            cv::VideoWriter::fourcc('M','J','P','G'),
            fps,
            cv::Size(width,height)
        );

        for (int i=0; i<N; i++) {
            unsigned char* src = big_buffer + i * frame_bytes;
            cv::Mat f(height, width, CV_8UC3, src);
            writer.write(f);
        }
        writer.release();
    }

    free(my_input);
    free(my_output);

    if (rank == 0) {
        free(big_buffer);
        free(send_counts);
        free(displs);
    }

    MPI_Finalize();
    return 0;
}

