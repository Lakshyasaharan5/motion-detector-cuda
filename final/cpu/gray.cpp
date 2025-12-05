#include <stdio.h>
#include <opencv2/opencv.hpp>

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
        printf("Error: cannot open input video: %s\n", in_name);
        return 1;
    }

    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0.0) fps = 30.0;

    int width  = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int height = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);

    printf("Input : %s\n", in_name);
    printf("Size  : %d x %d\n", width, height);
    printf("FPS   : %.2f\n", fps);

    int fourcc = cv::VideoWriter::fourcc('M', 'J', 'P', 'G'); // AVI, works for you
    cv::VideoWriter writer(out_name, fourcc, fps, cv::Size(width, height), false);
    if (!writer.isOpened()) {
        printf("Error: cannot open output video for write: %s\n", out_name);
        return 1;
    }

    cv::Mat frame;          // BGR, 8UC3
    cv::Mat gray(height, width, CV_8UC1);  // our manual grayscale

    int frame_index = 0;

    while (1) {
        if (!cap.read(frame) || frame.empty()) {
            printf("End of stream at frame %d\n", frame_index);
            break;
        }

        int y, x;
        for (y = 0; y < height; ++y) {
            const uchar* src_row = frame.ptr<uchar>(y);
            uchar* dst_row       = gray.ptr<uchar>(y);

            for (x = 0; x < width; ++x) {
                uchar b = src_row[3*x + 0];
                uchar g = src_row[3*x + 1];
                uchar r = src_row[3*x + 2];

                // Weighted formula: Y = 0.299 R + 0.587 G + 0.114 B
                // (same style as common grayscale conversions)
                float Y = 0.114f * b + 0.587f * g + 0.299f * r;
                if (Y < 0.0f)   Y = 0.0f;
                if (Y > 255.0f) Y = 255.0f;

                dst_row[x] = (uchar)(Y + 0.5f);  // round to nearest
            }
        }

        writer.write(gray);

        if ((frame_index % 50) == 0) {
            printf("Processed frame %d\n", frame_index);
        }

        ++frame_index;
    }

    cap.release();
    writer.release();

    printf("Done. Manually-grayscaled video saved to %s\n", out_name);
    return 0;
}

