#include <stdio.h>
#include <stdlib.h>
#include <opencv2/opencv.hpp>

void blurFrame(const cv::Mat& input, cv::Mat& output)
{
    int width  = input.cols;
    int height = input.rows;
    int chans  = input.channels();

    output.create(height, width, input.type());

    const int k = 10;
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

            // conv filter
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
    if (argc < 3) {
        printf("Usage: %s <input_video> <output_video>\n", argv[0]);
        return 1;
    }

    const char* in_name  = argv[1];
    const char* out_name = argv[2];

    cv::VideoCapture cap(in_name);
    if (!cap.isOpened()) {
        printf("Error opening input video\n");
        return 1;
    }

    int width  = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int height = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    int chans  = 3;
    int N      = 6;   
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0) fps = 30;  


    cv::VideoWriter writer(
        out_name,
        cv::VideoWriter::fourcc('M','J','P','G'),
        fps,
        cv::Size(width, height)
    );

    if (!writer.isOpened()) {
        printf("Error opening output video\n");
        return 1;
    }

    cv::Mat frame, out;
    int count = 0;

    while (cap.read(frame) && count < N) {
        blurFrame(frame, out);
        writer.write(out);
        if (count % 2 == 0)
            printf("Processed frame %d\n", count);
        count++;
    }

    cap.release();
    writer.release();

    printf("Processed %d frames.\n", count);
    return 0;
}

