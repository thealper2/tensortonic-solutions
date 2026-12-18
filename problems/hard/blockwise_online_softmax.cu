#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float load_elem(const void* base, long long elem_offset, int dtype_code) {
    if (dtype_code == 0) {
        return ((const float*)base)[elem_offset];
    } else if (dtype_code == 1) {
        return __half2float(((const __half*)base)[elem_offset]);
    } else {
        return __bfloat162float(((const __nv_bfloat16*)base)[elem_offset]);
    }
}

__device__ __forceinline__ void store_elem(void* base, long long elem_offset, float val, int dtype_code) {
    if (dtype_code == 0) {
        ((float*)base)[elem_offset] = val;
    } else if (dtype_code == 1) {
        ((__half*)base)[elem_offset] = __float2half(val);
    } else {
        ((__nv_bfloat16*)base)[elem_offset] = __float2bfloat16(val);
    }
}

__global__ void online_softmax_kernel(
    const void* input,
    void* output,
    int rows,
    int cols,
    long long input_row_stride,
    long long input_col_stride,
    long long output_row_stride,
    long long output_col_stride,
    int dtype_code
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    
    __shared__ float red_buf[1024];
    
    long long in_row_base = (long long)row * input_row_stride;
    long long out_row_base = (long long)row * output_row_stride;
    
    float local_max = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = load_elem(input, in_row_base + (long long)c * input_col_stride, dtype_code);
        if (v > local_max) local_max = v;
    }
    
    red_buf[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float other = red_buf[threadIdx.x + s];
            if (other > red_buf[threadIdx.x]) red_buf[threadIdx.x] = other;
        }
        __syncthreads();
    }
    float row_max = red_buf[0];
    
    float local_sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = load_elem(input, in_row_base + (long long)c * input_col_stride, dtype_code);
        local_sum += expf(v - row_max);
    }
    red_buf[threadIdx.x] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            red_buf[threadIdx.x] += red_buf[threadIdx.x + s];
        }
        __syncthreads();
    }
    float row_sum = red_buf[0];
    
    float inv_sum = 1.0f / row_sum;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = load_elem(input, in_row_base + (long long)c * input_col_stride, dtype_code);
        float p = expf(v - row_max) * inv_sum;
        store_elem(output, out_row_base + (long long)c * output_col_stride, p, dtype_code);
    }
}

extern "C" void solve(
    const void* input,
    void* output,
    int rows,
    int cols,
    long long input_row_stride,
    long long input_col_stride,
    long long output_row_stride,
    long long output_col_stride,
    int block_size,
    int dtype_code
) {
    if (
        rows < 0 ||
        cols < 0 ||
        block_size < 32 ||
        block_size > 1024 ||
        (block_size & (block_size - 1)) != 0 ||
        dtype_code < 0 ||
        dtype_code > 2
    ) {
        cudaDeviceSynchronize();
        return;
    }
    if (rows == 0 || cols == 0) {
        cudaDeviceSynchronize();
        return;
    }
    size_t shared_bytes = 2 * block_size * sizeof(float);
    online_softmax_kernel<<<rows, block_size, shared_bytes>>>(
        input,
        output,
        rows,
        cols,
        input_row_stride,
        input_col_stride,
        output_row_stride,
        output_col_stride,
        dtype_code
    );
    cudaDeviceSynchronize();
}
