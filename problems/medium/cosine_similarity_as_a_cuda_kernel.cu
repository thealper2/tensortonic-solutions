#include <cuda_runtime.h>
#include <math.h>

__global__ void cosine_partials_kernel(const float* A, const float* B, double* scratch, int N) {
    __shared__ double s_dot[256];
    __shared__ double s_aa[256];
    __shared__ double s_bb[256];

    int tid = threadIdx.x;
    int block = blockIdx.x;
    int block_size = blockDim.x;
    int stride = gridDim.x * block_size;

    double dot = 0.0, aa = 0.0, bb = 0.0;

    for (int i = block * block_size + tid; i < N; i += stride) {
        double a = (double)A[i];
        double b = (double)B[i];
        dot += a * b;
        aa += a * a;
        bb += b * b;
    }

    s_dot[tid] = dot;
    s_aa[tid] = aa;
    s_bb[tid] = bb;
    __syncthreads();

    for (int s = block_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_dot[tid] += s_dot[tid + s];
            s_aa[tid] += s_aa[tid + s];
            s_bb[tid] += s_bb[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        scratch[block * 3 + 0] = s_dot[0];
        scratch[block * 3 + 1] = s_aa[0];
        scratch[block * 3 + 2] = s_bb[0];
    }
}

__global__ void cosine_finalize_kernel(const double* scratch, float* result, int blocks) {
    double dot = 0.0, aa = 0.0, bb = 0.0;
    for (int b = 0; b < blocks; ++b) {
        dot += scratch[b * 3 + 0];
        aa += scratch[b * 3 + 1];
        bb += scratch[b * 3 + 2];
    }
    double denom = sqrt(aa) * sqrt(bb);
    double sim = (denom > 0.0) ? (dot / denom) : 0.0;
    result[0] = (float)sim;
}

extern "C" void solve(const float* A, const float* B, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    if (blocks > 1024) blocks = 1024;

    double* scratch;
    cudaMalloc(&scratch, 3 * blocks * sizeof(double));
    cosine_partials_kernel<<<blocks, threads>>>(A, B, scratch, N);
    cosine_finalize_kernel<<<1, 1>>>(scratch, result, blocks);
    cudaDeviceSynchronize();
    cudaFree(scratch);
}
