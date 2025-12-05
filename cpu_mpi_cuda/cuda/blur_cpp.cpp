#include <opencv2/opencv.hpp>
#include <iostream>
using namespace std;

extern "C" {
    void motion_blur_cuda(
        unsigned char *h_prev,
        unsigned char *h_curr,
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
        printf("Cannot open input video\n");
        return 1;
    }

    int width  = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int height = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    int chans  = 3;

    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0) fps = 30;

    int N = 300;  // number of frames to process

    int frame_bytes = width * height * chans;
    int gray_bytes  = width * height;

    cv::VideoWriter writer(
        out_name,
        cv::VideoWriter::fourcc('M','J','P','G'),
        fps,
        cv::Size(width, height),
        false   // grayscale output
    );

    if (!writer.isOpened()) {
        printf("Cannot open output file\n");
        return 1;
    }

    cv::Mat frame, prev, curr, out_gray;

    unsigned char* h_prev = new unsigned char[frame_bytes];
    unsigned char* h_curr = new unsigned char[frame_bytes];
    unsigned char* h_out  = new unsigned char[gray_bytes];

    bool first = true;
    int count = 0;

    while (cap.read(frame) && count < N)
    {
        memcpy(h_curr, frame.data, frame_bytes);

        if (first) {
            memcpy(h_prev, h_curr, frame_bytes);
            first = false;
        }

        int bx = 16, by = 16;
        int gx = (width  + bx - 1) / bx;
        int gy = (height + by - 1) / by;

        motion_blur_cuda(h_prev, h_curr, h_out,
                         width, height, chans,
                         gx, gy, bx, by);

        cv::Mat out(height, width, CV_8UC1, h_out);
        writer.write(out);

        memcpy(h_prev, h_curr, frame_bytes);

        if (count % 10 == 0)
            printf("Processed frame %d\n", count);

        count++;
    }

    printf("Finished %d frames.\n", count);

    delete[] h_prev;
    delete[] h_curr;
    delete[] h_out;

    cap.release();
    writer.release();
    return 0;
}

