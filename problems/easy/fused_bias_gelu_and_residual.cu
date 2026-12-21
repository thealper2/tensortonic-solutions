#include <cuda_runtime.h>

__global__ void kernel(const float* X, const float* bias, const float* residual, float* output,
                       int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * N) {
        int col = idx % N;
        float z = X[idx] + bias[col];
        float gelu = 0.5f * z * (1.0f + erff(z * 0.7071067811865475f));
        output[idx] = gelu + residual[idx];
    }
}

extern "C" void solve(const float* X, const float* bias, const float* residual, float* output,
                      int M, int N) {
    kernel<<<(M * N + 255) / 256, 256>>>(X, bias, residual, output, M, N);
    cudaDeviceSynchronize();
}