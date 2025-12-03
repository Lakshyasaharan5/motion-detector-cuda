#include <cuda_runtime.h>

// =======================================================
// BLUR KERNEL (your existing code, UNCHANGED)
// =======================================================

__constant__ float d_filter[1024];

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

// --- Your original tiled blur kernel (unchanged) ---
__global__ void blur_kernel(
    unsigned char *in,
    unsigned char *out,
    int width,
    int height,
    int chans,
    int k
)
{
    int TILE_X = blockDim.x;
    int TILE_Y = blockDim.y;

    int fullW = TILE_X + 2 * k;
    int fullH = TILE_Y + 2 * k;

    extern __shared__ unsigned char tile[];
    #define TILE_AT(y,x,c) tile[((y) * fullW + (x)) * 3 + (c)]

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    for (int y = ty; y < fullH; y += TILE_Y)
    for (int x = tx; x < fullW; x += TILE_X)
    {
        int gx = blockIdx.x * TILE_X + (x - k);
        int gy = blockIdx.y * TILE_Y + (y - k);

        if (gx >= 0 && gx < width && gy >= 0 && gy < height)
        {
            int g = (gy * width + gx) * chans;
            TILE_AT(y, x, 0) = in[g+0];
            TILE_AT(y, x, 1) = in[g+1];
            TILE_AT(y, x, 2) = in[g+2];
        }
        else
        {
            TILE_AT(y, x, 0) = 0;
            TILE_AT(y, x, 1) = 0;
            TILE_AT(y, x, 2) = 0;
        }
    }

    __syncthreads();

    int ox = blockIdx.x * TILE_X + tx;
    int oy = blockIdx.y * TILE_Y + ty;

    if (ox >= width || oy >= height) return;

    int tX = tx + k, tY = ty + k;
    float sumR=0, sumG=0, sumB=0;

    int filt = 2*k+1;
    int fidx = 0;

    for (int dy = -k; dy <= k; dy++)
    for (int dx = -k; dx <= k; dx++)
    {
        float w = d_filter[fidx++];
        int sY = tY + dy;
        int sX = tX + dx;

        sumR += w * TILE_AT(sY, sX, 0);
        sumG += w * TILE_AT(sY, sX, 1);
        sumB += w * TILE_AT(sY, sX, 2);
    }

    int outIdx = (oy * width + ox) * chans;
    out[outIdx+0] = (unsigned char)sumR;
    out[outIdx+1] = (unsigned char)sumG;
    out[outIdx+2] = (unsigned char)sumB;
}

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
    static unsigned char *d_in=nullptr, *d_out=nullptr;
    static bool init=false;
    static int allocBytes=0;

    int sizeBytes = width * height * chans;

    if (!init || allocBytes != sizeBytes)
    {
        if (d_in)  cudaFree(d_in);
        if (d_out) cudaFree(d_out);

        cudaMalloc(&d_in,  sizeBytes);
        cudaMalloc(&d_out, sizeBytes);

        allocBytes = sizeBytes;
        init = true;
    }

    cudaMemcpy(d_in, h_in, sizeBytes, cudaMemcpyHostToDevice);

    dim3 block(bx_dim, by_dim);
    dim3 grid(gx_dim, gy_dim);

    int k = 10;
    int fullW = bx_dim + 2*k;
    int fullH = by_dim + 2*k;
    size_t smem = fullW * fullH * chans;

    blur_kernel<<<grid,block,smem>>>(d_in, d_out, width, height, chans, k);

    cudaMemcpy(h_out, d_out, sizeBytes, cudaMemcpyDeviceToHost);
}


// =======================================================
// GPU MOTION MASK (NEW)
// =======================================================

// 1. Grayscale
__global__
void to_gray_kernel(unsigned char* in, unsigned char* out,
                    int width, int height, int chans)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = (y * width + x) * chans;

    unsigned char b = in[idx+0];
    unsigned char g = in[idx+1];
    unsigned char r = in[idx+2];

    unsigned char gray = (unsigned char)(0.299f*r + 0.587f*g + 0.114f*b);

    out[y * width + x] = gray;
}

// 2. Abs diff
__global__
void absdiff_kernel(unsigned char* curr,
                    unsigned char* prev,
                    unsigned char* out,
                    int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int i = y * width + x;

    int d = curr[i] - prev[i];
    if (d < 0) d = -d;

    out[i] = (unsigned char)d;
}

// 3. Threshold
__global__
void threshold_kernel(unsigned char* in,
                      unsigned char* out,
                      int width, int height,
                      int T)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int i = y * width + x;

    out[i] = (in[i] > T ? 255 : 0);
}


// Wrapper used by MPI program
extern "C"
void motion_mask_cuda(
    unsigned char* h_prev,
    unsigned char* h_curr,
    unsigned char* h_out,
    int width,
    int height,
    int chans,
    int gx_dim,
    int gy_dim,
    int bx_dim,
    int by_dim
)
{
    int N = width * height;
    int rgbBytes = N * chans;
    int grayBytes= N;

    static unsigned char *d_prev=nullptr, *d_curr=nullptr;
    static unsigned char *d_gray_prev=nullptr, *d_gray_curr=nullptr;
    static unsigned char *d_diff=nullptr, *d_mask=nullptr;
    static bool init=false;

    if (!init)
    {
        cudaMalloc(&d_prev, rgbBytes);
        cudaMalloc(&d_curr, rgbBytes);
        cudaMalloc(&d_gray_prev, grayBytes);
        cudaMalloc(&d_gray_curr, grayBytes);
        cudaMalloc(&d_diff, grayBytes);
        cudaMalloc(&d_mask, grayBytes);
        init = true;
    }

    cudaMemcpy(d_prev, h_prev, rgbBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_curr, h_curr, rgbBytes, cudaMemcpyHostToDevice);

    dim3 block(bx_dim, by_dim);
    dim3 grid(gx_dim, gy_dim);

    to_gray_kernel<<<grid, block>>>(d_prev, d_gray_prev, width, height, chans);
    to_gray_kernel<<<grid, block>>>(d_curr, d_gray_curr, width, height, chans);

    absdiff_kernel<<<grid, block>>>(d_gray_curr, d_gray_prev, d_diff,
                                    width, height);

    threshold_kernel<<<grid, block>>>(d_diff, d_mask,
                                      width, height, 20);

    cudaMemcpy(h_out, d_mask, grayBytes, cudaMemcpyDeviceToHost);
}

