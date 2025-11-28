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

/***********************************************
 * CUDA KERNEL: uncessary filter calc moved out
 ***********************************************/
__global__ void blur_kernel(
    unsigned char *in,
    unsigned char *out,
    int width,
    int height,
    int chans,
    int k,
    float kv
)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) 
        return;

    int idx = (y * width + x) * chans;

    // ---- Border: copy input ----
    if (x < k || y < k || x >= width - k || y >= height - k) {
        out[idx + 0] = in[idx + 0];
        out[idx + 1] = in[idx + 1];
        out[idx + 2] = in[idx + 2];
        return;
    }

    // ---- Precompute row base ----
    int base_y = y * width * chans;

    float sum0 = 0, sum1 = 0, sum2 = 0;

    // ---- Optimized summation ----
    for (int dy = -k; dy <= k; dy++) {

        int row_ptr = base_y + (dy * width * chans);

        for (int dx = -k; dx <= k; dx++) {

            int p = row_ptr + (x + dx) * chans;

            sum0 += in[p + 0];
            sum1 += in[p + 1];
            sum2 += in[p + 2];
        }
    }

    out[idx + 0] = (unsigned char)(sum0 * kv);
    out[idx + 1] = (unsigned char)(sum1 * kv);
    out[idx + 2] = (unsigned char)(sum2 * kv);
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

    int size_bytes = width * height * chans;

    cudaMalloc(&d_in,  size_bytes);
    cudaMalloc(&d_out, size_bytes);

    cudaMemcpy(d_in, h_in, size_bytes, cudaMemcpyHostToDevice);

    dim3 grid(gx_dim, gy_dim);
    dim3 block(bx_dim, by_dim);

    int k = 10;
    int filt = 2*k + 1;
    float kv = 1.0f / (float)(filt * filt);

    blur_kernel<<<grid, block>>>(d_in, d_out, width, height, chans, k, kv);

    cudaMemcpy(h_out, d_out, size_bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_in);
    cudaFree(d_out);
}

