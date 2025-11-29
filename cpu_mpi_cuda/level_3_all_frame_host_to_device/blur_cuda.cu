#include <cuda_runtime.h>

extern "C" 
void blurFrames_cuda(
    unsigned char *h_in_all,
    unsigned char *h_out_all,
    int width,
    int height,
    int chans,
    int frame_count
);

// constant memory filter (max 31x31 radius <= 15)
__constant__ float d_filter[1024];


// -------------------------------------------------------------
// Same blur kernel (per-frame processing)
// -------------------------------------------------------------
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
    {
        for (int x = tx; x < fullW; x += TILE_X)
        {
            int gx = blockIdx.x * TILE_X + (x - k);
            int gy = blockIdx.y * TILE_Y + (y - k);

            if (gx >= 0 && gx < width && gy >= 0 && gy < height)
            {
                int g = (gy * width + gx) * chans;
                TILE_AT(y, x, 0) = in[g + 0];
                TILE_AT(y, x, 1) = in[g + 1];
                TILE_AT(y, x, 2) = in[g + 2];
            }
            else
            {
                TILE_AT(y, x, 0) = 0;
                TILE_AT(y, x, 1) = 0;
                TILE_AT(y, x, 2) = 0;
            }
        }
    }

    __syncthreads();

    int ox = blockIdx.x * TILE_X + tx;
    int oy = blockIdx.y * TILE_Y + ty;

    if (ox >= width || oy >= height)
        return;

    int tX = tx + k;
    int tY = ty + k;

    float sumR = 0, sumG = 0, sumB = 0;
    int filt = 2*k + 1;
    int fidx = 0;

    for (int dy = -k; dy <= k; dy++)
    {
        for (int dx = -k; dx <= k; dx++)
        {
            float w = d_filter[fidx++];
            int sY = tY + dy;
            int sX = tX + dx;

            sumR += w * TILE_AT(sY, sX, 0);
            sumG += w * TILE_AT(sY, sX, 1);
            sumB += w * TILE_AT(sY, sX, 2);
        }
    }

    int outIdx = (oy * width + ox) * chans;
    out[outIdx + 0] = (unsigned char)sumR;
    out[outIdx + 1] = (unsigned char)sumG;
    out[outIdx + 2] = (unsigned char)sumB;
}



// -------------------------------------------------------------
// NEW WRAPPER: Process ALL frames for this MPI rank
// -------------------------------------------------------------
extern "C"
void blurFrames_cuda(
    unsigned char *h_in_all,
    unsigned char *h_out_all,
    int width,
    int height,
    int chans,
    int frame_count
)
{
    static unsigned char *d_in_all  = nullptr;
    static unsigned char *d_out_all = nullptr;
    static bool gpu_initialized = false;
    static int allocated_bytes = 0;

    int frame_bytes = width * height * chans;
    int total_bytes = frame_count * frame_bytes;

    // ---------------------------------------------------------
    // Allocate GPU buffers (one time)
    // ---------------------------------------------------------
    if (!gpu_initialized || allocated_bytes < total_bytes)
    {
        if (d_in_all)  cudaFree(d_in_all);
        if (d_out_all) cudaFree(d_out_all);

        cudaMalloc(&d_in_all,  total_bytes);
        cudaMalloc(&d_out_all, total_bytes);

        allocated_bytes = total_bytes;
        gpu_initialized = true;
    }

    // ---------------------------------------------------------
    // Upload filter to constant memory (one time)
    // ---------------------------------------------------------
    static bool filter_loaded = false;
    if (!filter_loaded)
    {
        int k = 10;
        int fsize = (2*k + 1) * (2*k + 1);

        float *flt = (float*)malloc(fsize * sizeof(float));
        float val = 1.0f / fsize;
        for (int i = 0; i < fsize; i++) flt[i] = val;

        cudaMemcpyToSymbol(d_filter, flt, fsize * sizeof(float));
        free(flt);

        filter_loaded = true;
    }

    // ---------------------------------------------------------
    // Copy ALL frames to GPU at once
    // ---------------------------------------------------------
    cudaMemcpy(d_in_all, h_in_all, total_bytes, cudaMemcpyHostToDevice);

    // ---------------------------------------------------------
    // Launch kernel repeatedly, one launch per frame
    // ---------------------------------------------------------
    int bx_dim = 16, by_dim = 16;
    int gx_dim = (width  + bx_dim - 1) / bx_dim;
    int gy_dim = (height + by_dim - 1) / by_dim;

    dim3 block(bx_dim, by_dim);
    dim3 grid(gx_dim, gy_dim);

    int k = 10;
    int fullW = bx_dim + 2*k;
    int fullH = by_dim + 2*k;
    size_t smem = fullW * fullH * chans * sizeof(unsigned char);

    for (int f = 0; f < frame_count; f++)
    {
        unsigned char* d_in  = d_in_all  + f * frame_bytes;
        unsigned char* d_out = d_out_all + f * frame_bytes;

        blur_kernel<<<grid, block, smem>>>(d_in, d_out,
                                           width, height, chans, k);
    }

    cudaDeviceSynchronize();

    // ---------------------------------------------------------
    // Copy ALL frames back to CPU at once
    // ---------------------------------------------------------
    cudaMemcpy(h_out_all, d_out_all, total_bytes, cudaMemcpyDeviceToHost);
}

