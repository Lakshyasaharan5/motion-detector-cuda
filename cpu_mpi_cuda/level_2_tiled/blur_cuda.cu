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

// ------------------------------------------------------------
// Constant memory filter (max 31x31 = radius <= 15)
// ------------------------------------------------------------
__constant__ float d_filter[1024];


// ============================================================
// PMPP-Style Tiled Convolution with Thread Coarsening
// ============================================================
__global__ void blur_kernel(
    unsigned char *in,
    unsigned char *out,
    int width,
    int height,
    int chans,
    int k               // blur radius
)
{
    // Block dimensions (inner compute region)
    int TILE_X = blockDim.x;
    int TILE_Y = blockDim.y;

    // Full tile (inner + halo)
    int fullW = TILE_X + 2 * k;
    int fullH = TILE_Y + 2 * k;

    extern __shared__ unsigned char tile[];

    // Macro for tile access
    #define TILE_AT(y,x,c) tile[((y) * fullW + (x)) * 3 + (c)]

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // ------------------------------------------------------------
    // Step 1: THREAD-COARSENED TILE LOAD
    // each thread loads multiple tile elements in strides
    // ------------------------------------------------------------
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

    // ------------------------------------------------------------
    // Step 2: Only inner TILE_X × TILE_Y threads compute output
    // ------------------------------------------------------------
    int ox = blockIdx.x * TILE_X + tx;
    int oy = blockIdx.y * TILE_Y + ty;

    if (ox >= width || oy >= height)
        return;

    int tX = tx + k;
    int tY = ty + k;

    float sumR = 0, sumG = 0, sumB = 0;
    int filt = 2*k + 1;
    int fidx = 0;

    // PMPP-style convolution over tile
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



// ============================================================
// WRAPPER - CALLED FROM YOUR MPI PROGRAM
// ============================================================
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

    // ------------------------------------------------------------
    // Setup filter
    // ------------------------------------------------------------
    int k = 10;
    int fsize = 2*k + 1;

    float *temp = (float*)malloc(fsize * fsize * sizeof(float));
    float kv = 1.0f / (float)(fsize * fsize);

    for (int i = 0; i < fsize * fsize; i++)
        temp[i] = kv;

    cudaMemcpyToSymbol(d_filter, temp, fsize*fsize*sizeof(float));
    free(temp);

    // ------------------------------------------------------------
    // Block/grid from MPI program
    // ------------------------------------------------------------
    dim3 block(bx_dim, by_dim);
    dim3 grid(gx_dim, gy_dim);

    // Shared memory needed for tile
    int fullW = bx_dim + 2*k;
    int fullH = by_dim + 2*k;
    size_t smem = fullW * fullH * 3 * sizeof(unsigned char);

    // ------------------------------------------------------------
    // Launch
    // ------------------------------------------------------------
    blur_kernel<<<grid, block, smem>>>(
        d_in, d_out,
        width, height, chans,
        k
    );

    cudaMemcpy(h_out, d_out, size_bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_in);
    cudaFree(d_out);
}

