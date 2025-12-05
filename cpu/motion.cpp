#include <stdio.h>
#include <stdlib.h>
#include <opencv2/opencv.hpp>

void bgrToGray(const cv::Mat& input, cv::Mat& gray)
{
    int width  = input.cols;
    int height = input.rows;
    int chans  = input.channels();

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

void absDiff(
    const cv::Mat& a,
    const cv::Mat& b,
    cv::Mat& out
) {
    int width  = a.cols;
    int height = a.rows;

    out.create(height, width, CV_8UC1);

    const unsigned char* A = a.data;
    const unsigned char* B = b.data;
    unsigned char* O       = out.data;

    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {

            int center = y*width + x;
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

void threshold(
    const cv::Mat& src,
    cv::Mat& dst
) {
    int width  = src.cols;
    int height = src.rows;

    dst.create(height, width, CV_8UC1);

    const unsigned char* S = src.data;
    unsigned char* D       = dst.data;

    int total = width * height;

    int T = 2;

    for (int i = 0; i < total; ++i) {
        D[i] = (S[i] > T ? 255 : 0);
    }
}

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
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 0) fps = 30;  
    int N      = 300;

    cv::VideoWriter writer(
        out_name,
        cv::VideoWriter::fourcc('M','J','P','G'),
        fps,
        cv::Size(width, height),
        false
    );

    cv::Mat frame, prevGray, currGray, diff, mask;

    bool first = true;
    int count = 0;

    while (cap.read(frame) && count < N) {

        computeMotionMask_BAD(
            prevGray,
            frame,
            currGray,
            diff,
            mask,
            first
        );

        first = false;
        prevGray = currGray.clone();

        writer.write(mask);

        if (count % 2 == 0)
            printf("Processed frame %d\n", count);

        count++;
    }

    cap.release();
    writer.release();

    printf("Processed %d frames.\n", count);
    return 0;
}

