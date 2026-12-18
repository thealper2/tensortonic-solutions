#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

__global__ void cross_entropy_row_kernel(const float* logits, const int* target, float* loss, int B, int C) {
    int row = blockIdx.x;
    if (row >= B) return;

    const float* row_logits = logits + (size_t)row * C;
    int t = target[row];

    __shared__ float smem_red[256];
    __shared__ float s_max;

    float local_max = -FLT_MAX;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = row_logits[c];
        if (v > local_max) local_max = v;
    }
    smem_red[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (smem_red[threadIdx.x + s] > smem_red[threadIdx.x])
                smem_red[threadIdx.x] = smem_red[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) s_max = smem_red[0];
    __syncthreads();
    float row_max = s_max;

    float local_sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        local_sum += expf(row_logits[c] - row_max);
    }
    smem_red[threadIdx.x] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem_red[threadIdx.x] += smem_red[threadIdx.x + s];
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float sum_exp = smem_red[0];
        float log_sum_exp = logf(sum_exp) + row_max;
        float target_logit = row_logits[t];
        float row_loss = log_sum_exp - target_logit;
        atomicAdd(loss, row_loss);
    }
}

__global__ void cross_entropy_finalize_kernel(float* loss, int B) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        loss[0] = loss[0] / (float)B;
    }
}

extern "C" void solve(const float* logits, const int* target, float* loss, int B, int C) {
    cudaMemset(loss, 0, sizeof(float));

    int threads = 256;
    dim3 blocks(B);
    cross_entropy_row_kernel<<<blocks, threads>>>(logits, target, loss, B, C);
    cross_entropy_finalize_kernel<<<1, 1>>>(loss, B);
    cudaDeviceSynchronize();
}