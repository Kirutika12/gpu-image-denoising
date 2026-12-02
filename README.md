# GPU Image Denoising and Enhancement

## Project Overview
This project implements image denoising using CPU and GPU processing. It uses CUDA to perform Gaussian filtering on grayscale images and compares the GPU implementation with the CPU implementation.

The project demonstrates how parallel processing can be applied to image processing tasks.

## Objectives
- Reduce noise in images using Gaussian filtering.
- Implement image denoising using CUDA.
- Compare CPU and GPU execution times.
- Verify the similarity of CPU and GPU output images.

## Technologies Used
- C++
- CUDA
- OpenCV
- Makefile
- Linux

## Algorithms
### CPU Implementation
The CPU implementation uses OpenCV's GaussianBlur function to smooth the grayscale image.

### GPU Implementation
The GPU implementation uses a CUDA kernel. Each CUDA thread processes one pixel and applies a 3×3 Gaussian filter.

The kernel uses a 16×16 thread block configuration.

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
├── Makefile
├── run.sh
└── README.md
```

## Requirements
- NVIDIA GPU
- CUDA Toolkit
- C++ compiler
- OpenCV

## How to Run
Clone or download the repository and navigate to the project folder.

```bash
chmod +x run.sh
./run.sh
```

To provide a different input image and output prefix:

```bash
./image_denoise.exe images/Lena.png results/denoised
```

## Results
The program generates:
- CPU denoised image
- GPU denoised image
- Performance comparison CSV file

The CPU and GPU output images were visually compared and found to be nearly identical.

The program also reports CPU execution time, GPU execution time, speedup, and mean absolute difference.

## Challenges and Learning
This project helped demonstrate CUDA memory allocation, host-to-device and device-to-host memory transfers, CUDA thread indexing, grid and block configuration, and GPU kernel execution.

One challenge was that GPU execution overhead can be significant for small images because memory transfers and allocation take additional time.

## Future Improvements
- Implement shared-memory optimization.
- Process color images directly.
- Compare multiple image sizes.
- Add additional filters such as median and bilateral filtering.
- Optimize GPU execution time.
