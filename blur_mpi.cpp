#include <stdio.h>
#include <opencv2/opencv.hpp>

void blurImage(const cv::Mat& input, cv::Mat& output)
{
    int width  = input.cols;
    int height = input.rows;
    int chans  = input.channels();

    output.create(height, width, input.type());

    const float kernel[5][5] = {
        {1/25.f, 1/25.f, 1/25.f, 1/25.f, 1/25.f},
        {1/25.f, 1/25.f, 1/25.f, 1/25.f, 1/25.f},
        {1/25.f, 1/25.f, 1/25.f, 1/25.f, 1/25.f},
        {1/25.f, 1/25.f, 1/25.f, 1/25.f, 1/25.f},
        {1/25.f, 1/25.f, 1/25.f, 1/25.f, 1/25.f}
    };

    int k = 2; // radius for 5×5

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {

            // Skip borders
            if (y < k || y >= height-k || x < k || x >= width-k) {
                memcpy(output.ptr<uchar>(y) + x*chans,
                       input.ptr<uchar>(y) + x*chans,
                       chans);
                continue;
            }

            float sum[3] = {0,0,0};

            for (int ky = -k; ky <= k; ++ky) {
                for (int kx = -k; kx <= k; ++kx) {
                    const uchar* p = input.ptr<uchar>(y + ky) + (x + kx)*chans;
                    float kv = kernel[ky+k][kx+k];
                    for (int c = 0; c < chans; ++c)
                        sum[c] += kv * p[c];
                }
            }

            uchar* outp = output.ptr<uchar>(y) + x*chans;
            for (int c = 0; c < chans; ++c)
                outp[c] = (uchar)sum[c];
        }
    }
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        printf("Usage: %s <input> <output>\n", argv[0]);
        return 1;
    }
    const char* in_name  = argv[1];
    const char* out_name = argv[2];

    cv::VideoCapture cap(in_name);
    if (!cap.isOpened()) {
        printf("Error: cannot open input video: %s\n", in_name);
        return 1;
    }

    double fps  = cap.get(cv::CAP_PROP_FPS);
    int width   = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int height  = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    int chans   = 3;

    int N = 60;  // number of frames to store
    int frame_bytes = width * height * chans;
    int total_bytes = N * frame_bytes;

    // BIG BUFFER
    unsigned char* big_buffer = (unsigned char*)malloc(total_bytes);
    if (!big_buffer) {
        printf("Error: failed to allocate memory\n");
        return 1;
    }

    // Temporary Mat used for reading
    cv::Mat frame;
    int frame_index = 0;

    // Read 60 frames and flatten into big_buffer
    while (cap.read(frame) && !frame.empty() && frame_index < N) {

        // Pointer to this frame in big buffer
        unsigned char* dest = big_buffer + frame_index * frame_bytes;

        // Copy raw pixel bytes (contiguous)
        memcpy(dest, frame.data, frame_bytes);

        if (frame_index % 10 == 0)
            printf("Read & stored frame %d\n", frame_index);

        frame_index++;
    }

    cap.release();

    printf("Stored %d frames, total bytes = %d MB\n",
           frame_index, total_bytes / (1024*1024));

    // ------------------------- 
    // For now: write them back to verify correctness
    // -------------------------

    cv::VideoWriter writer(out_name,
                           cv::VideoWriter::fourcc('M','J','P','G'),
                           fps,
                           cv::Size(width,height),
                           true);

    if (!writer.isOpened()) {
        printf("Error: cannot open output video\n");
        free(big_buffer);
        return 1;
    }

    for (int i = 0; i < frame_index; i++) {

        unsigned char* src = big_buffer + i * frame_bytes;

        // Reconstruct cv::Mat from raw pointer (NO COPY)
        cv::Mat f(height, width, CV_8UC3, src);

        // Write to output video
        writer.write(f);

        if (i % 10 == 0)
            printf("Wrote frame %d\n", i);
    }

    writer.release();
    free(big_buffer);

    printf("Done! Flatten + rebuild test finished.\n");
    return 0;
}

