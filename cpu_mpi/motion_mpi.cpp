#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <opencv2/opencv.hpp>

//
// ==== CPU BAD MOTION MASK FUNCTIONS (same as CPU version) ====
//

void bgrToGray(const cv::Mat& input, cv::Mat& gray)
{
    int width  = input.cols;
    int height = input.rows;

    gray.create(height, width, CV_8UC1);

    const unsigned char* in = input.data;
    unsigned char* out      = gray.data;

    int total = width * height;

    for (int i = 0; i < total; ++i) {
        unsigned char b = in[3*i + 0];
        unsigned char g = in[3*i + 1];
        unsigned char r = in[3*i + 2];
        out[i] = (unsigned char)(0.114f*b + 0.587f*g + 0.299f*r);
    }
}

void absDiff(const cv::Mat& a, const cv::Mat& b, cv::Mat& out)
{
    int width  = a.cols;
    int height = a.rows;

    out.create(height, width, CV_8UC1);

    const unsigned char* A = a.data;
    const unsigned char* B = b.data;
    unsigned char* O       = out.data;

    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {

            int center = y * width + x;
            int maxDiff = 0;

            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    int idx = (y+dy)*width + (x+dx);
                    int d = A[idx] - B[idx];
                    if (d < 0) d = -d;
                    if (d > maxDiff) maxDiff = d;
                }
            }

            O[center] = (unsigned char)maxDiff;
        }
    }
}

void threshold(const cv::Mat& src, cv::Mat& dst)
{
    int total = src.cols * src.rows;

    dst.create(src.rows, src.cols, CV_8UC1);

    const unsigned char* S = src.data;
    unsigned char* D       = dst.data;

    int T = 2;   // intentionally bad threshold (big ghosts)

    for (int i = 0; i < total; ++i)
        D[i] = (S[i] > T ? 255 : 0);
}

//
// CPU bad mask (same as CPU version)
//
void computeMotionMask_BAD(
    const cv::Mat& prevGray,
    const cv::Mat& currFrame,
    cv::Mat& currGray,
    cv::Mat& diff,
    cv::Mat& mask,
    bool first
) {
    bgrToGray(currFrame, currGray);

    if (first) {
        mask = cv::Mat::zeros(currGray.size(), CV_8UC1);
        return;
    }

    absDiff(currGray, prevGray, diff);
    threshold(diff, mask);
}

//
// =============== MPI PROGRAM ===============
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
    int N = 300;
    double fps = 30.0;

    unsigned char* big_buffer = NULL;

    //
    // Rank 0 reads frames into memory (same as CPU)
    //
    if (rank == 0) {

        cv::VideoCapture cap(in_name);
        if (!cap.isOpened()) {
            printf("Error opening video\n");
            MPI_Finalize();
            return 1;
        }

        width  = cap.get(cv::CAP_PROP_FRAME_WIDTH);
        height = cap.get(cv::CAP_PROP_FRAME_HEIGHT);

        fps = cap.get(cv::CAP_PROP_FPS);
        if (fps <= 0) fps = 30;

        frame_bytes = width * height * chans;

        big_buffer = (unsigned char*)malloc(frame_bytes * N);

        cv::Mat frame;
        int idx = 0;

        while (cap.read(frame) && idx < N) {
            memcpy(big_buffer + idx * frame_bytes, frame.data, frame_bytes);
            idx++;
        }

        N = idx;  
        cap.release();

        printf("Rank 0: Loaded %d frames\n", N);
    }

    //
    // Broadcast metadata
    //
    MPI_Bcast(&width,1,MPI_INT,0,MPI_COMM_WORLD);
    MPI_Bcast(&height,1,MPI_INT,0,MPI_COMM_WORLD);
    MPI_Bcast(&frame_bytes,1,MPI_INT,0,MPI_COMM_WORLD);
    MPI_Bcast(&N,1,MPI_INT,0,MPI_COMM_WORLD);

    //
    // Compute my chunk
    //
    int chunk = N / size;
    int extra = N % size;

    int my_count  = (rank < extra ? chunk+1 : chunk);
    int my_offset = (rank < extra ? rank*(chunk+1)
                                  : rank*chunk + extra);

    int my_bytes = my_count * frame_bytes;

    unsigned char* my_input = (unsigned char*)malloc(my_bytes);
    unsigned char* my_output = (unsigned char*)malloc(my_bytes);

    //
    // Scatter frames
    //
    int* send_counts = NULL;
    int* displs = NULL;

    if (rank == 0) {
        send_counts = (int*)malloc(size*sizeof(int));
        displs      = (int*)malloc(size*sizeof(int));

        int offset = 0;
        for (int r=0; r<size; r++) {
            int cnt = (r < extra ? chunk+1 : chunk);
            send_counts[r] = cnt * frame_bytes;
            displs[r]      = offset;
            offset += cnt * frame_bytes;
        }
    }

    MPI_Scatterv(
        big_buffer, send_counts, displs, MPI_UNSIGNED_CHAR,
        my_input, my_bytes, MPI_UNSIGNED_CHAR,
        0, MPI_COMM_WORLD
    );

    //
    // Each rank computes BAD motion mask on its chunk
    //
    cv::Mat prevGray, currFrame, currGray, diff, mask;

    bool first = true;

    // If this rank is not rank 0 AND this chunk does not start at frame 0,
    // we must initialize prevGray so absDiff does not crash.
    if (my_offset != 0 && my_count > 0) {
        unsigned char* f0 = my_input + 0 * frame_bytes;
        cv::Mat firstFrame(height, width, CV_8UC3, f0);
        bgrToGray(firstFrame, prevGray);
        first = false;  // pretend we already have a previous frame
    }

    for (int i = 0; i < my_count; i++) {

        currFrame = cv::Mat(height, width, CV_8UC3,
                            my_input + i * frame_bytes);

        bool first = (i == 0 && my_offset == 0);

        computeMotionMask_BAD(prevGray, currFrame, currGray, diff, mask, first);

        prevGray = currGray.clone();

        memcpy(my_output + i * frame_bytes, mask.data, width * height);

        if (i % 20 == 0)
            printf("Rank %d processed frame %d\n", rank, my_offset + i);
    }

    //
    // Gather motion masks
    //
    MPI_Gatherv(my_output, my_bytes, MPI_UNSIGNED_CHAR,
                big_buffer, send_counts, displs, MPI_UNSIGNED_CHAR,
                0, MPI_COMM_WORLD);

    //
    // Rank 0 writes the output video
    //
    if (rank == 0) {

        cv::VideoWriter writer(
            out_name,
            cv::VideoWriter::fourcc('M','J','P','G'),
            fps,
            cv::Size(width, height),
            false
        );

        for (int i = 0; i < N; i++) {
            unsigned char* src = big_buffer + i * frame_bytes;
            cv::Mat f(height, width, CV_8UC1, src);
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

