#include <cuda_runtime.h>

__global__ void softmax_kernel(const float* input, float* output, int N) {
    // Write the float32 results into output; this kernel returns no value.
    __shared__ float sdata[256];
    
    float local_max = -INFINITY;
    for (int i = threadIdx.x; i < N; i+= blockDim.x) {
        local_max = fmaxf(local_max, input[i]);
    }

    sdata[threadIdx.x] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>=1) {
        if (threadIdx.x < stride) {
            sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    float m = sdata[0];
    __syncthreads();

    float local_sum = 0.0;
    
    for (int i = threadIdx.x; i < N; i+= blockDim.x) {
        local_sum += expf(input[i] - m);
    }

    sdata[threadIdx.x] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride>>=1) {
        if (threadIdx.x < stride){
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float sum = sdata[0];
    __syncthreads();

    for (int i = threadIdx.x; i < N; i+= blockDim.x) {
        output[i] = expf(input[i] - m) / sum;
    }

}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    // We use only one block, because of shared memory and block-stride loop. 
    softmax_kernel<<<1, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}