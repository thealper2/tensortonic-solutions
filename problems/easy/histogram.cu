#include <cuda_runtime.h>

__global__ void kernel(const int* values, int* output, int N, int bins) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int bin = values[idx];
        if (bin >= 0 && bin < bins) {
            atomicAdd(&output[bin], 1);
        }
    }
}

extern "C" void solve(const int* values, int* output, int N, int bins) {
    cudaMemset(output, 0, bins * sizeof(int));
    kernel<<<(N + 255) / 256, 256>>>(values, output, N, bins);
    cudaDeviceSynchronize();
}