#include <cuda_runtime.h>
#include <float.h>

__global__ void argmax_kernel(const float* input, float* block_vals, int* block_idxs, int N) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];

    int tid = threadIdx.x;
    int global = blockIdx.x * blockDim.x + tid;

    float best_val;
    int best_idx;
    if (global < N) {
        best_val = input[global];
        best_idx = global;
    } else {
        best_val = -FLT_MAX;
        best_idx = N;
    }

    s_val[tid] = best_val;
    s_idx[tid] = best_idx;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            int oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_vals[blockIdx.x] = s_val[0];
        block_idxs[blockIdx.x] = s_idx[0];
    }
}

__global__ void argmax_finalize_kernel(const float* block_vals, const int* block_idxs, int* result, int num_blocks) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];

    int tid = threadIdx.x;

    if (tid < num_blocks) {
        s_val[tid] = block_vals[tid];
        s_idx[tid] = block_idxs[tid];
    } else {
        s_val[tid] = -FLT_MAX;
        s_idx[tid] = 0x7fffffff;
    }
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            int oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[0] = s_idx[0];
    }
}

extern "C" void solve(const float* input, int* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    float* block_vals = nullptr;
    int* block_idxs = nullptr;
    cudaMalloc(&block_vals, blocks * sizeof(float));
    cudaMalloc(&block_idxs, blocks * sizeof(int));

    argmax_kernel<<<blocks, threads>>>(input, block_vals, block_idxs, N);
    argmax_finalize_kernel<<<1, threads>>>(block_vals, block_idxs, result, blocks);
    cudaDeviceSynchronize();

    cudaFree(block_vals);
    cudaFree(block_idxs);
}
