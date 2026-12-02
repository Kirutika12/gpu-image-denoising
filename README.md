# GPU Image Denoising and Enhancement

## Project Overview

GPU Image Denoising and Enhancement is a CUDA-based image processing project that implements Gaussian filtering using both CPU and GPU processing.

The project uses C++, CUDA, and OpenCV to denoise grayscale images and compare the output and execution time of CPU and GPU implementations.

The GPU implementation uses CUDA parallel processing, where each thread processes one pixel of the input image.

## Objectives

- Reduce image noise using Gaussian filtering.
- Implement image denoising using CUDA C++.
- Compare CPU and GPU image processing results.
- Measure CPU and GPU execution time.
- Understand CUDA memory allocation and data transfer.
- Explore GPU parallel processing for image enhancement.

## Technologies Used

- C++
- CUDA C++
- NVIDIA CUDA Toolkit
- OpenCV
- Makefile
- Linux

## Algorithms

### CPU Implementation

The CPU implementation uses the OpenCV `GaussianBlur()` function to apply a 3×3 Gaussian filter to the grayscale image.

The Gaussian filter smooths the image by calculating weighted averages of neighboring pixels.

### GPU Implementation

The GPU implementation uses a custom CUDA kernel named `gaussianDenoiseKernel`.

Each CUDA thread calculates its pixel coordinates using:

```cpp
int x = blockIdx.x * blockDim.x + threadIdx.x;
int y = blockIdx.y * blockDim.y + threadIdx.y;
```

Each thread processes one pixel and applies a 3×3 Gaussian filter using neighboring pixel values.

The kernel uses:

- 3×3 Gaussian filter
- 16×16 CUDA threads per block
- CUDA grid and block indexing
- GPU global memory
- Host-to-device and device-to-host memory transfers

The GPU output is compared with the CPU output using the mean absolute difference.

## Project Structure

```text
gpu_image_denoising/
├── src/
│   ├── main.cpp
│   ├── denoise_cpu.cpp
│   └── denoise_gpu.cu
├── images/
│   └── Lena.png
├── results/
│   ├── denoised_cpu.png
│   ├── denoised_gpu.png
│   └── performance.csv
├── screenshots/
│   └── gpu_denoising_terminal.png
├── Makefile
├── run.sh
├── .gitignore
└── README.md
```

## Requirements

The following software and hardware are required:

- NVIDIA GPU
- NVIDIA CUDA Toolkit
- CUDA-compatible compiler (`nvcc`)
- C++ compiler (`g++`)
- OpenCV
- Linux environment

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/Kirutika12/gpu-image-denoising.git
```

### 2. Navigate to the project folder

```bash
cd gpu-image-denoising
```

### 3. Make the run script executable

```bash
chmod +x run.sh
```

### 4. Run the project

```bash
./run.sh
```

The script cleans previous build