#include <cuda_runtime.h>
#include <float.h>

__global__ void argmin_kernel(const float* input, float* block_vals, int* block_idxs, int N) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    float val = FLT_MAX;
    int best_idx = INT_MAX;
    if (idx < N) {
        val = input[idx];
        best_idx = idx;
    }

    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    s_val[tid] = val;
    s_idx[tid] = best_idx;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            float ov = s_val[tid + s];
            int oi = s_idx[tid + s];
            float cv = s_val[tid];
            int ci = s_idx[tid];
            if (ov < cv || (ov == cv && oi < ci)) {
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

__global__ void argmin_finalize_kernel(const float* block_vals, const int* block_idxs, int* result, int num_blocks) {
    int tid = threadIdx.x;

    float val = FLT_MAX;
    int best_idx = INT_MAX;
    for (int i = tid; i < num_blocks; i += blockDim.x) {
        float v = block_vals[i];
        int idx = block_idxs[i];
        if (v < val || (v == val && idx < best_idx)) {
            val = v;
            best_idx = idx;
        }
    }

    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    s_val[tid] = val;
    s_idx[tid] = best_idx;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            float ov = s_val[tid + s];
            int oi = s_idx[tid + s];
            float cv = s_val[tid];
            int ci = s_idx[tid];
            if (ov < cv || (ov == cv && oi < ci)) {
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

    argmin_kernel<<<blocks, threads>>>(input, block_vals, block_idxs, N);
    argmin_finalize_kernel<<<1, threads>>>(block_vals, block_idxs, result, blocks);
    cudaDeviceSynchronize();

    cudaFree(block_vals);
    cudaFree(block_idxs);
}
