#include <cuda_runtime.h>

// =======================================================
// ORIGINAL BLUR KERNEL (unchanged)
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

// ------------ TILED GPU BLUR KERNEL (unchanged) ----------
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
    #define TILE_AT(y,x,c) tile[((y) * fullW + (x)) * chans + (c)]

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Load tile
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
    int fidx = 0;

    for (int dy = -k; dy <= k; dy++)
    for (int dx = -k; dx <= k; dx++)
    {
        float w = d_filter[fidx++];
        int yy = tY + dy;
        int xx = tX + dx;

        sumR += w * TILE_AT(yy, xx, 0);
        sumG += w * TILE_AT(yy, xx, 1);
        sumB += w * TILE_AT(yy, xx, 2);
    }

    int outIdx = (oy * width + ox) * chans;
    out[outIdx+0] = (unsigned char)sumR;
    out[outIdx+1] = (unsigned char)sumG;
    out[outIdx+2] = (unsigned char)sumB;
}

// ------------ BLUR WRAPPER (unchanged) ----------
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

        // upload filter
        int k = 10;
        int fsize = (2*k+1)*(2*k+1);

        float* flt = (float*)malloc(fsize*sizeof(float));
        float v = 1.0f / fsize;
        for(int i=0;i<fsize;i++) flt[i] = v;

        cudaMemcpyToSymbol(d_filter, flt, fsize*sizeof(float));
        free(flt);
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
// MOTION MASK + SNEAKY GPU BLUR
// =======================================================

// 1-channel kernels remain identical
__global__
void to_gray_kernel(unsigned char* in, unsigned char* out,
                    int width, int height, int chans)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x>=width || y>=height) return;

    int idx = (y*width + x)*chans;
    unsigned char b=in[idx], g=in[idx+1], r=in[idx+2];
    out[y*width+x] = (unsigned char)(0.299f*r + 0.587f*g + 0.114f*b);
}

__global__
void absdiff_kernel(unsigned char* curr,
                    unsigned char* prev,
                    unsigned char* out,
                    int width, int height)
{
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x>=width || y>=height) return;

    int i = y*width + x;
    int d = curr[i] - prev[i];
    out[i] = (unsigned char)(d<0 ? -d : d);
}

__global__
void threshold_kernel(unsigned char* in,
                      unsigned char* out,
                      int width, int height,
                      int T)
{
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x>=width || y>=height) return;

    int i = y*width + x;
    out[i] = (in[i] > T ? 255 : 0);
}

// Convert 1-channel mask to 3-channel
__global__
void expand_to_rgb(unsigned char* in, unsigned char* out,
                   int width, int height)
{
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x>=width || y>=height) return;

    int i = y*width+x;
    int o = i*3;
    unsigned char v = in[i];
    out[o]=out[o+1]=out[o+2]=v;
}

// Convert blurred RGB mask back to grayscale
__global__
void rgb_to_gray(unsigned char* in, unsigned char* out,
                 int width, int height)
{
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x>=width || y>=height) return;

    int o = (y*width + x)*3;
    unsigned char b=in[o], g=in[o+1], r=in[o+2];
    out[y*width+x] = (r+g+b)/3;
}

// max(original_mask, blurred_mask)
__global__
void fuse_masks(unsigned char* a, unsigned char* b, unsigned char* out,
                int width, int height)
{
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x>=width || y>=height) return;

    int i = y*width+x;
    out[i] = max(a[i], b[i]);
}

// =======================================================
// MAIN GPU WRAPPER (RETURN SNEAKY-BLURRED MASK)
// =======================================================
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
    int rgbBytes = N*chans;
    int grayBytes=N;

    static unsigned char *d_prev,*d_curr,*d_gray_prev,*d_gray_curr;
    static unsigned char *d_diff,*d_mask;
    static unsigned char *d_mask_rgb,*d_blurred_rgb,*d_blurred_gray,*d_final;
    static bool init=false;

    if (!init)
    {
        cudaMalloc(&d_prev, rgbBytes);
        cudaMalloc(&d_curr, rgbBytes);
        cudaMalloc(&d_gray_prev, grayBytes);
        cudaMalloc(&d_gray_curr, grayBytes);
        cudaMalloc(&d_diff, grayBytes);
        cudaMalloc(&d_mask, grayBytes);

        cudaMalloc(&d_mask_rgb,     rgbBytes);
        cudaMalloc(&d_blurred_rgb,  rgbBytes);
        cudaMalloc(&d_blurred_gray, grayBytes);
        cudaMalloc(&d_final,        grayBytes);
        init=true;
    }

    cudaMemcpy(d_prev, h_prev, rgbBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_curr, h_curr, rgbBytes, cudaMemcpyHostToDevice);

    dim3 block(bx_dim, by_dim);
    dim3 grid(gx_dim, gy_dim);

    // Step 1: Compute perfect mask
    to_gray_kernel<<<grid,block>>>(d_prev, d_gray_prev, width,height,chans);
    to_gray_kernel<<<grid,block>>>(d_curr, d_gray_curr, width,height,chans);
    absdiff_kernel<<<grid,block>>>(d_gray_curr, d_gray_prev, d_diff,
                                   width,height);
    threshold_kernel<<<grid,block>>>(d_diff, d_mask,
                                     width,height, 20);

    // Step 2: Expand mask to RGB so blur kernel can run
    expand_to_rgb<<<grid,block>>>(d_mask, d_mask_rgb, width,height);

    // Step 3: BLUR THE MASK (sneaky blur)
    blur_kernel<<<grid,block,
        (bx_dim + 20)*(by_dim + 20)*3>>>(d_mask_rgb,
                                         d_blurred_rgb,
                                         width,height,3,10);

    // Step 4: Convert blurred RGB → grayscale
    rgb_to_gray<<<grid,block>>>(d_blurred_rgb, d_blurred_gray,
                                width,height);

    // Step 5: Combine original + blurred
    fuse_masks<<<grid,block>>>(d_mask, d_blurred_gray, d_final,
                               width,height);

    // Step 6: Return final sneaky mask
    cudaMemcpy(h_out, d_final, grayBytes, cudaMemcpyDeviceToHost);
}

