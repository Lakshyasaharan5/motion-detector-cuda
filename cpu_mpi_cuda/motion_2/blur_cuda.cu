#include <cuda_runtime.h>

extern "C" {
    void motion_blur_cuda(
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
    );
}

//////////////////////////////////////////////////////
// CONSTANT FILTER FOR BLUR (k = 10 → 21×21 kernel)
//////////////////////////////////////////////////////

__constant__ float d_filter[1024];  
// supports up to k<=15 (31×31), we use k=10

//////////////////////////////////////////////////////
// GRAYSCALE KERNEL
//////////////////////////////////////////////////////

__global__ void to_gray_kernel(
    unsigned char* in,
    unsigned char* gray,
    int width,
    int height,
    int chans
)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = (y * width + x) * chans;

    unsigned char b = in[idx + 0];
    unsigned char g = in[idx + 1];
    unsigned char r = in[idx + 2];

    gray[y * width + x] = (unsigned char)(0.114f*b + 0.587f*g + 0.299f*r);
}

//////////////////////////////////////////////////////
// ABS DIFF KERNEL
//////////////////////////////////////////////////////

__global__ void absdiff_kernel(
    unsigned char* a,
    unsigned char* b,
    unsigned char* out,
    int width,
    int height
)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int i = y * width + x;
    int d = a[i] - b[i];
    if (d < 0) d = -d;

    out[i] = (unsigned char)d;
}

//////////////////////////////////////////////////////
// THRESHOLD KERNEL
//////////////////////////////////////////////////////

__global__ void threshold_kernel(
    unsigned char* in,
    unsigned char* out,
    int width,
    int height,
    int T
)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int i = y * width + x;
    out[i] = (in[i] > T ? 255 : 0);
}

//////////////////////////////////////////////////////
// BLUR KERNEL (TILED, SHARED MEMORY, k=10)
//////////////////////////////////////////////////////

__global__ void blur_kernel(
    unsigned char* in,
    unsigned char* out,
    int width,
    int height,
    int chans,
    int k
)
{
    int TILE_X = blockDim.x;
    int TILE_Y = blockDim.y;

    int fullW = TILE_X + 2*k;
    int fullH = TILE_Y + 2*k;

    extern __shared__ unsigned char tile[];
    #define TILE(y,x,c) tile[((y)*fullW + (x))*3 + (c)]

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Load tile (with halo)
    for (int yy = ty; yy < fullH; yy += TILE_Y) {
        for (int xx = tx; xx < fullW; xx += TILE_X) {
            int gx = blockIdx.x * TILE_X + (xx - k);
            int gy = blockIdx.y * TILE_Y + (yy - k);

            if (gx >= 0 && gy >= 0 && gx < width && gy < height) {
                int gi = (gy * width + gx) * chans;
                TILE(yy, xx, 0) = in[gi + 0];
                TILE(yy, xx, 1) = in[gi + 1];
                TILE(yy, xx, 2) = in[gi + 2];
            } else {
                TILE(yy, xx, 0) = 0;
                TILE(yy, xx, 1) = 0;
                TILE(yy, xx, 2) = 0;
            }
        }
    }

    __syncthreads();

    // Compute blur for center tile region
    int ox = blockIdx.x * TILE_X + tx;
    int oy = blockIdx.y * TILE_Y + ty;

    if (ox >= width || oy >= height) return;

    int tX = tx + k;
    int tY = ty + k;

    float sR = 0, sG = 0, sB = 0;
    int fsize = 2*k + 1;
    int fidx = 0;

    for (int dy = -k; dy <= k; dy++) {
        for (int dx = -k; dx <= k; dx++) {
            float w = d_filter[fidx++];
            int yy = tY + dy;
            int xx = tX + dx;
            sB += w * TILE(yy, xx, 0);
            sG += w * TILE(yy, xx, 1);
            sR += w * TILE(yy, xx, 2);
        }
    }

    int outIdx = (oy * width + ox) * chans;
    out[outIdx + 0] = (unsigned char)sB;
    out[outIdx + 1] = (unsigned char)sG;
    out[outIdx + 2] = (unsigned char)sR;
}

//////////////////////////////////////////////////////
// COMPOSITE KERNEL: fg = curr, bg = blurred
//////////////////////////////////////////////////////

__global__ void composite_kernel(
    unsigned char* curr,
    unsigned char* blurred,
    unsigned char* mask,
    unsigned char* out,
    int width,
    int height,
    int chans
)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int i = y * width + x;
    int ic = i * chans;

    if (mask[i] > 0) {
        out[ic + 0] = curr[ic + 0];
        out[ic + 1] = curr[ic + 1];
        out[ic + 2] = curr[ic + 2];
    } else {
        out[ic + 0] = blurred[ic + 0];
        out[ic + 1] = blurred[ic + 1];
        out[ic + 2] = blurred[ic + 2];
    }
}

//////////////////////////////////////////////////////
// MAIN C++ WRAPPER CALLED BY MPI
//////////////////////////////////////////////////////

extern "C"
void motion_blur_cuda(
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
    int grayBytes = N;

    // Static GPU buffers reused across frames
    static unsigned char *d_prev = nullptr, *d_curr = nullptr;
    static unsigned char *d_gray_prev = nullptr, *d_gray_curr = nullptr;
    static unsigned char *d_diff = nullptr, *d_mask = nullptr;
    static unsigned char *d_blur = nullptr, *d_out = nullptr;

    static bool gpu_init = false;

    if (!gpu_init) {
        cudaMalloc(&d_prev, rgbBytes);
        cudaMalloc(&d_curr, rgbBytes);
        cudaMalloc(&d_gray_prev, grayBytes);
        cudaMalloc(&d_gray_curr, grayBytes);
        cudaMalloc(&d_diff, grayBytes);
        cudaMalloc(&d_mask, grayBytes);
        cudaMalloc(&d_blur, rgbBytes);
        cudaMalloc(&d_out, rgbBytes);

        // Upload blur filter
        int k = 10;
        int fsize = (2*k + 1) * (2*k + 1);
        float* h_filter = (float*)malloc(fsize * sizeof(float));
        float v = 1.0f / fsize;
        for (int i = 0; i < fsize; i++) h_filter[i] = v;

        cudaMemcpyToSymbol(d_filter, h_filter, fsize * sizeof(float));
        free(h_filter);

        gpu_init = true;
    }

    cudaMemcpy(d_prev, h_prev, rgbBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_curr, h_curr, rgbBytes, cudaMemcpyHostToDevice);

    dim3 block(bx_dim, by_dim);
    dim3 grid(gx_dim, gy_dim);

    // 1. GRAYSCALE
    to_gray_kernel<<<grid, block>>>(d_prev, d_gray_prev, width, height, chans);
    to_gray_kernel<<<grid, block>>>(d_curr, d_gray_curr, width, height, chans);

    // 2. ABS DIFF
    absdiff_kernel<<<grid, block>>>(d_gray_curr, d_gray_prev, d_diff, width, height);

    // 3. THRESHOLD (T=20)
    threshold_kernel<<<grid, block>>>(d_diff, d_mask, width, height, 20);

    // 4. BLUR CURRENT FRAME
    int k = 10;
    int fullW = bx_dim + 2*k;
    int fullH = by_dim + 2*k;
    int smem = fullW * fullH * chans * sizeof(unsigned char);

    blur_kernel<<<grid, block, smem>>>(d_curr, d_blur, width, height, chans, k);

    // 5. COMPOSITE FG/BG
    composite_kernel<<<grid, block>>>(
        d_curr, d_blur, d_mask, d_out,
        width, height, chans
    );

    // 6. COPY BACK
    cudaMemcpy(h_out, d_out, rgbBytes, cudaMemcpyDeviceToHost);
}

