#include <mpi.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <cstring>

using namespace std;

#define MASTER 0

// ============================================================
// CPU MOTION MASK FUNCTIONS (manual)
// ============================================================

// 1. BGR → Grayscale
inline void bgr_to_gray(
    const unsigned char* bgr,
    unsigned char* gray,
    int width,
    int height
) {
    int pixels = width * height;
    for (int i = 0; i < pixels; i++) {
        int b = bgr[3*i + 0];
        int g = bgr[3*i + 1];
        int r = bgr[3*i + 2];
        gray[i] = (unsigned char)(0.114*b + 0.587*g + 0.299*r);
    }
}

// 2. absdiff
inline void absdiff_gray(
    const unsigned char* a,
    const unsigned char* b,
    unsigned char* out,
    int width,
    int height
) {
    int total = width * height;
    for (int i = 0; i < total; i++) {
        int d = a[i] - b[i];
        out[i] = (unsigned char)(d < 0 ? -d : d);
    }
}

// 3. threshold
inline void threshold_binary(
    const unsigned char* src,
    unsigned char* dst,
    int width,
    int height,
    int thresh,
    unsigned char maxval
) {
    int total = width * height;
    for (int i = 0; i < total; i++) {
        dst[i] = (src[i] > thresh ? maxval : 0);
    }
}

// 4. morphological 5×5 ellipse
static const int SE5[5][5] = {
    {0,1,1,1,0},
    {1,1,1,1,1},
    {1,1,1,1,1},
    {1,1,1,1,1},
    {0,1,1,1,0}
};

// 5. dilation
inline void dilate5x5(
    const unsigned char* src,
    unsigned char* dst,
    int width,
    int height
) {
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {

            unsigned char m = 0;

            for (int ky = -2; ky <= 2; ky++) {
                int yy = y + ky;
                if (yy < 0 || yy >= height) continue;

                for (int kx = -2; kx <= 2; kx++) {
                    if (!SE5[ky+2][kx+2]) continue;

                    int xx = x + kx;
                    if (xx < 0 || xx >= width) continue;

                    unsigned char v = src[yy*width + xx];
                    if (v > m) m = v;
                }
            }

            dst[y*width + x] = m;
        }
    }
}

// 6. erosion
inline void erode5x5(
    const unsigned char* src,
    unsigned char* dst,
    int width,
    int height
) {
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {

            unsigned char m = 255;

            for (int ky = -2; ky <= 2; ky++) {
                int yy = y + ky;
                if (yy < 0 || yy >= height) continue;

                for (int kx = -2; kx <= 2; kx++) {
                    if (!SE5[ky+2][kx+2]) continue;

                    int xx = x + kx;
                    if (xx < 0 || xx >= width) continue;

                    unsigned char v = src[yy*width + xx];
                    if (v < m) m = v;
                }
            }

            dst[y*width + x] = m;
        }
    }
}

// 7. morphology close = dilate → erode
inline void morph_close5x5(
    const unsigned char* src,
    unsigned char* dst,
    unsigned char* temp,
    int width,
    int height
) {
    dilate5x5(src, temp, width, height);
    erode5x5(temp, dst, width, height);
}

// 8. full manual mask pipeline
inline void compute_motion_mask(
    const unsigned char* prev_gray,
    const unsigned char* curr_bgr,
    unsigned char* curr_gray,
    unsigned char* diff,
    unsigned char* temp1,
    unsigned char* temp2,
    unsigned char* mask,
    int width,
    int height,
    bool first_frame
) {
    bgr_to_gray(curr_bgr, curr_gray, width, height);

    if (first_frame) {
        memset(mask, 0, width * height);
        return;
    }

    absdiff_gray(curr_gray, prev_gray, diff, width, height);
    threshold_binary(diff, mask, width, height, 20, 255);
    //morph_close5x5(mask, temp1, temp2, width, height);
    //dilate5x5(temp1, mask, width, height);
}

// ============================================================
// MAIN PROGRAM
// ============================================================

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 2) {
        if (rank == MASTER)
            printf("Usage: %s <input video>\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    const char* in_name = argv[1];

    int width=0, height=0, chans=3;
    int N = 500;
    int frame_bytes = 0;
    int total_bytes = 0;
    double fps = 30.0;

    unsigned char* big_buffer = nullptr;

    // ===============================
    // Rank 0 reads video
    // ===============================
    if (rank == MASTER) {
        cv::VideoCapture cap(in_name);
        if (!cap.isOpened()) {
            printf("Cannot open video\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }

        width  = cap.get(cv::CAP_PROP_FRAME_WIDTH);
        height = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
        fps    = cap.get(cv::CAP_PROP_FPS);
        if (fps <= 0) fps = 30;

        frame_bytes = width * height * chans;
        total_bytes = frame_bytes * N;

        big_buffer = (unsigned char*)malloc(total_bytes);

        cv::Mat frame;
        int idx=0;
        while (cap.read(frame) && idx < N) {
            memcpy(big_buffer + idx*frame_bytes, frame.data, frame_bytes);
            idx++;
        }
        cap.release();

        N = idx;
        total_bytes = N * frame_bytes;

        printf("[MASTER] Loaded %d frames\n", N);
    }

    // broadcast metadata
    MPI_Bcast(&width,1,MPI_INT,MASTER,MPI_COMM_WORLD);
    MPI_Bcast(&height,1,MPI_INT,MASTER,MPI_COMM_WORLD);
    MPI_Bcast(&chans,1,MPI_INT,MASTER,MPI_COMM_WORLD);
    MPI_Bcast(&frame_bytes,1,MPI_INT,MASTER,MPI_COMM_WORLD);
    MPI_Bcast(&N,1,MPI_INT,MASTER,MPI_COMM_WORLD);

    if (N == 0) {
        if (rank == MASTER) printf("No frames loaded.\n");
        MPI_Finalize();
        return 0;
    }

    // scatter logic
    int chunk = N / size;
    int extra = N % size;

    int my_count  = (rank < extra ? chunk+1 : chunk);
    int my_offset = (rank < extra ? rank*(chunk+1)
                                  : rank*chunk + extra);

    int my_bytes = my_count * frame_bytes;

    unsigned char* my_input = (unsigned char*)malloc(my_bytes);

    // scatter
    int* send_counts = nullptr;
    int* displs = nullptr;

    if (rank == MASTER) {
        send_counts = (int*)malloc(size*sizeof(int));
        displs = (int*)malloc(size*sizeof(int));
        int off=0;
        for (int r=0; r<size; r++) {
            int cnt = (r < extra ? chunk+1 : chunk);
            send_counts[r] = cnt * frame_bytes;
            displs[r] = off;
            off += cnt * frame_bytes;
        }
    }

    MPI_Scatterv(
        big_buffer, send_counts, displs, MPI_UNSIGNED_CHAR,
        my_input, my_bytes, MPI_UNSIGNED_CHAR,
        MASTER, MPI_COMM_WORLD
    );

    // Workers do nothing to frames (no blur/cuda)
    // Gather back unchanged frames

    MPI_Gatherv(
        my_input, my_bytes, MPI_UNSIGNED_CHAR,
        big_buffer, send_counts, displs, MPI_UNSIGNED_CHAR,
        MASTER, MPI_COMM_WORLD
    );

    // ============================================================
    // MASTER computes motion mask only
    // ============================================================
    if (rank == MASTER) {

        cv::VideoWriter mask_w(
            "motion_mask.avi",
            cv::VideoWriter::fourcc('M','J','P','G'),
            fps,
            cv::Size(width, height),
            false
        );

        if (!mask_w.isOpened()) {
            printf("Cannot open motion_mask.avi\n");
            MPI_Abort(MPI_COMM_WORLD,1);
        }

        unsigned char* prev_gray = new unsigned char[width*height];
        unsigned char* curr_gray = new unsigned char[width*height];
        unsigned char* diff      = new unsigned char[width*height];
        unsigned char* temp1     = new unsigned char[width*height];
        unsigned char* temp2     = new unsigned char[width*height];
        unsigned char* mask      = new unsigned char[width*height];

        bool first = true;

        for (int i=0; i<N; i++) {

            unsigned char* frame_bgr = big_buffer + i*frame_bytes;

            compute_motion_mask(
                prev_gray,
                frame_bgr,
                curr_gray,
                diff,
                temp1,
                temp2,
                mask,
                width,
                height,
                first
            );
            first = false;

            memcpy(prev_gray, curr_gray, width*height);

            cv::Mat out(height, width, CV_8UC1, mask);
            mask_w.write(out);
        }

        mask_w.release();

        delete[] prev_gray;
        delete[] curr_gray;
        delete[] diff;
        delete[] temp1;
        delete[] temp2;
        delete[] mask;
    }

    free(my_input);
    if (rank == MASTER) {
        free(big_buffer);
        free(send_counts);
        free(displs);
    }

    MPI_Finalize();
    return 0;
}

