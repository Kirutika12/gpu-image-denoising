
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

#include <chrono>
#include <iostream>
#include <stdexcept>

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t error = call;                             \
        if (error != cudaSuccess) {                           \
            throw std::runtime_error(cudaGetErrorString(error)); \
        }                                                     \
    } while (0)

__global__ void gaussianDenoiseKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const float kernel[3][3] = {
        {1.0f, 2.0f, 1.0f},
        {2.0f, 4.0f, 2.0f},
        {1.0f, 2.0f, 1.0f}
    };

    float sum = 0.0f;
    float weightSum = 0.0f;

    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {

            int nx = x + dx;
            int ny = y + dy;

            // Replicate border pixels.
            nx = max(0, min(nx, width - 1));
            ny = max(0, min(ny, height - 1));

            float weight = kernel[dy + 1][dx + 1];

            int index = ny * width + nx;

            sum += input[index] * weight;
            weightSum += weight;
        }
    }

    int outputIndex = y * width + x;

    output[outputIndex] =
        static_cast<unsigned char>(sum / weightSum);
}

void denoiseGPU(
    const cv::Mat& input,
    cv::Mat& output,
    double& gpuTimeMs
) {
    if (input.empty() || input.type() != CV_8UC1) {
        throw std::runtime_error(
            "GPU input must be a non-empty grayscale image."
        );
    }

    cv::Mat continuousInput = input.isContinuous()
        ? input
        : input.clone();

    int width = continuousInput.cols;
    int height = continuousInput.rows;

    size_t size = static_cast<size_t>(width) * height;

    unsigned char* d_input = nullptr;
    unsigned char* d_output = nullptr;

    auto start = std::chrono::high_resolution_clock::now();

    try {
        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&d_input),
            size
        ));

        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&d_output),
            size
        ));

        CUDA_CHECK(cudaMemcpy(
            d_input,
            continuousInput.data,
            size,
            cudaMemcpyHostToDevice
        ));

        dim3 block(16, 16);

        dim3 grid(
            (width + block.x - 1) / block.x,
            (height + block.y - 1) / block.y
        );

        gaussianDenoiseKernel<<<grid, block>>>(
            d_input,
            d_output,
            width,
            height
        );

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        output.create(height, width, CV_8UC1);

        CUDA_CHECK(cudaMemcpy(
            output.data,
            d_output,
            size,
            cudaMemcpyDeviceToHost
        ));

    } catch (...) {
        if (d_input != nullptr) {
            cudaFree(d_input);
        }

        if (d_output != nullptr) {
            cudaFree(d_output);
        }

        throw;
    }

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));

    auto end = std::chrono::high_resolution_clock::now();

    gpuTimeMs =
        std::chrono::duration<double, std::milli>(
            end - start
        ).count();
}
