#include <stdio.h>
#include <opencv2/opencv.hpp>

float* createBoxKernel(int radius)
{
    int K = 2 * radius + 1;
    int size = K * K;

    float* kernel = (float*)malloc(sizeof(float) * size);
    if (!kernel) return NULL;

    float value = 1.0f / (float)size;

    for (int i = 0; i < size; i++)
        kernel[i] = value;

    return kernel;
}

void blurKernel(const cv::Mat& input, cv::Mat& output, const float* kernel, int radius) {
    int width  = input.cols;
    int height = input.rows;
    int chans  = input.channels();

    output.create(height, width, input.type());

    int K = 2 * radius + 1;

    for (int y = 0; y < height; y++) {
        const unsigned char* row_in  = input.ptr(y);
        unsigned char* row_out       = output.ptr(y);

        for (int x = 0; x < width; x++) {

            if (y < radius || y >= height - radius || x < radius || x >= width  - radius)
            {
                memcpy(row_out + x * chans, row_in  + x * chans, chans);
                continue;
            }

            float sum[3] = {0.f, 0.f, 0.f};

            for (int ky = -radius; ky <= radius; ky++) {
                const unsigned char* prow = input.ptr(y + ky);

                for (int kx = -radius; kx <= radius; kx++) {

                    const unsigned char* p = prow + (x + kx) * chans;
                    float kv = kernel[(ky + radius) * K + (kx + radius)];

                    for (int c = 0; c < chans; c++)
                        sum[c] += kv * p[c];
                }
            }

            unsigned char* outp = row_out + x * chans;
            for (int c = 0; c < chans; c++)
                outp[c] = (unsigned char)sum[c];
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
    int radius = 5;

    float* kernel = createBoxKernel(radius);
    if (!kernel) {
        printf("Error allocating kernel\n");
        return 1;
    }

    cv::VideoCapture cap(in_name);
    if (!cap.isOpened()) {
        printf("Error: cannot open input video: %s\n", in_name);
        free(kernel);
        return 1;
    }

    double fps  = cap.get(cv::CAP_PROP_FPS);
    int width   = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int height  = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    int fourcc  = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');

    cv::VideoWriter writer(out_name, fourcc, fps, cv::Size(width, height), true);
    if (!writer.isOpened()) {
        printf("Error: cannot open output: %s\n", out_name);
        free(kernel);
        return 1;
    }

    cv::Mat frame, blurred;
    int frame_index = 0;

    while (cap.read(frame) && !frame.empty() && frame_index < 60) {

        blurKernel(frame, blurred, kernel, radius);

        writer.write(blurred);

        if (frame_index % 10 == 0)
            printf("Processed frame %d\n", frame_index);

        frame_index++;
    }

    free(kernel);
    cap.release();
    writer.release();

    printf("Done. Blurred first %d frames saved to %s\n", frame_index, out_name);
    return 0;
}

