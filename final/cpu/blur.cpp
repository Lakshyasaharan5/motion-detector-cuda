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

void blurImageDynamicKernel(const cv::Mat& input, cv::Mat& output)
{
    int width  = input.cols;
    int height = input.rows;
    int chans  = input.channels();

    output.create(height, width, input.type());

    int k = 10;                 
    int K = 2*k + 1;           
    float v = 1.0f / (K * K);  

    std::vector<std::vector<float>> kernel(K, std::vector<float>(K, v));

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


void blurImageFast(const cv::Mat& input, cv::Mat& output)
{
    int width  = input.cols;
    int height = input.rows;
    int chans  = input.channels();

    output.create(height, width, input.type());

    int k = 2; 

    cv::Mat temp(height, width, input.type());

    // horizontal pass
    for (int y = 0; y < height; ++y) {
        const uchar* in_row = input.ptr<uchar>(y);
        uchar* temp_row = temp.ptr<uchar>(y);

        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < chans; ++c) {

                int sum = 0;
                for (int dx = -k; dx <= k; ++dx) {
                    int xx = x + dx;
                    if (xx < 0) xx = 0;
                    if (xx >= width) xx = width - 1;

                    sum += in_row[xx * chans + c];
                }
                temp_row[x * chans + c] = sum / 5;
            }
        }
    }

    // vertical pass
    for (int y = 0; y < height; ++y) {
        uchar* out_row = output.ptr<uchar>(y);

        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < chans; ++c) {

                int sum = 0;
                for (int dy = -k; dy <= k; ++dy) {
                    int yy = y + dy;
                    if (yy < 0) yy = 0;
                    if (yy >= height) yy = height - 1;

                    sum += temp.ptr<uchar>(yy)[x * chans + c];
                }
                out_row[x * chans + c] = sum / 5;
            }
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
    int fourcc  = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
    cv::VideoWriter writer(out_name, fourcc, fps, cv::Size(width, height), true);
    if (!writer.isOpened()) {
        printf("Error: cannot open output: %s\n", out_name);
        return 1;
    }

    int frame_index = 0;
    cv::Mat frame, blurred;
    while (cap.read(frame) && !frame.empty() && frame_index < 150) {
        blurImageDynamicKernel(frame, blurred);
        //blurImageFast(frame, blurred);
        //cv::blur(frame, blurred, cv::Size(25, 25));
        writer.write(blurred);
        if (frame_index % 10 == 0)
            printf("Processed frame %d\n", frame_index);
        ++frame_index;
    }

    cap.release();
    writer.release();
    printf("Done. Blurred first %d frames saved to %s\n", frame_index, out_name);
    return 0;
}

