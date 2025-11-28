/*
  CUDA blur kernel (exact CPU logic)
  C-style pointers, no OpenCV, no C++ classes
*/

#include <cuda_runtime.h>

extern "C" 
void blurImage_cuda(
    unsigned char *h_in,
    unsigned char *h_out,
    int width,
    int height,
    int chans,
    int gx_dim,
    int gy_dim,
    int bx_dim,
    int by_dim
);

/***************************************
 * CUDA KERNEL: simple box blur
 ***************************************/
__global__ void blur_kernel(
    unsigned char *in,
    unsigned char *out,
    int width,
    int height,
    int chans
)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) 
        return;

    int k = 10;
    int size = (2*k + 1);
    float kv = 1.0f / (float)(size * size);

    int idx = (y * width + x) * chans;

    // ---- Border: copy input ----
    if (x < k || y < k || x >= width - k || y >= height - k) {
        for (int c = 0; c < chans; c++)
            out[idx + c] = in[idx + c];
        return;
    }

    // ---- Exact same sum logic as CPU ----
    float sum0 = 0, sum1 = 0, sum2 = 0;

    for (int dy = -k; dy <= k; dy++) {
        for (int dx = -k; dx <= k; dx++) {
            int p = ((y + dy) * width + (x + dx)) * chans;
            sum0 += in[p + 0] * kv;
            sum1 += in[p + 1] * kv;
            sum2 += in[p + 2] * kv;
        }
    }

    out[idx + 0] = (unsigned char)sum0;
    out[idx + 1] = (unsigned char)sum1;
    out[idx + 2] = (unsigned char)sum2;
}

/********************************************
 * CUDA WRAPPER (host function called by C++)
 ********************************************/
extern "C"
void blurImage_cuda(
    unsigned char *h_in,
    unsigned char *h_out,
    int width,
    int height,
    int chans,
    int gx_dim,
    int gy_dim,
    int bx_dim,
    int by_dim
)
{
    unsigned char *d_in  = nullptr;
    unsigned char *d_out = nullptr;

    int size = width * height * chans * sizeof(unsigned char);

    // ---- Allocate device memory ----
    cudaMalloc((void**)&d_in,  size);
    cudaMalloc((void**)&d_out, size);

    // ---- Copy frame to device ----
    cudaMemcpy(d_in, h_in, size, cudaMemcpyHostToDevice);

    // ---- Launch kernel ----
    dim3 grid(gx_dim, gy_dim);
    dim3 block(bx_dim, by_dim);

    blur_kernel<<<grid, block>>>(d_in, d_out, width, height, chans);

    // ---- Copy blurred frame back ----
    cudaMemcpy(h_out, d_out, size, cudaMemcpyDeviceToHost);

    // ---- Cleanup ----
    cudaFree(d_in);
    cudaFree(d_out);
}

