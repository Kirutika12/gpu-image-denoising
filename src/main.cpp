
#include <opencv2/opencv.hpp>

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

void denoiseCPU(
    const cv::Mat &input,
    cv::Mat &output,
    int kernelSize);

void denoiseGPU(
    const cv::Mat &input,
    cv::Mat &output,
    double &gpuTimeMs);

int main(int argc, char *argv[])
{
    try
    {
        std::string inputPath = "images/Lena.png";
        std::string outputPrefix = "results/denoised";

        if (argc >= 2)
        {
            inputPath = argv[1];
        }

        if (argc >= 3)
        {
            outputPrefix = argv[2];
        }

        cv::Mat image = cv::imread(
            inputPath,
            cv::IMREAD_COLOR);

        if (image.empty())
        {
            std::cerr << "Error: Cannot load image: "
                      << inputPath << std::endl;
            return 1;
        }

        cv::Mat grayImage;

        cv::cvtColor(
            image,
            grayImage,
            cv::COLOR_BGR2GRAY);

        std::cout << "GPU Image Denoising Project"
                  << std::endl;

        std::cout << "Input image: "
                  << inputPath << std::endl;

        std::cout << "Image size: "
                  << grayImage.cols << " x "
                  << grayImage.rows << std::endl;

        // CPU denoising
        cv::Mat cpuOutput;

        auto cpuStart =
            std::chrono::high_resolution_clock::now();

        denoiseCPU(
            grayImage,
            cpuOutput,
            3);

        auto cpuEnd =
            std::chrono::high_resolution_clock::now();

        double cpuTimeMs =
            std::chrono::duration<double, std::milli>(
                cpuEnd - cpuStart)
                .count();

        // GPU denoising
        cv::Mat gpuOutput;
        double gpuTimeMs = 0.0;

        denoiseGPU(
            grayImage,
            gpuOutput,
            gpuTimeMs);

        // Compare CPU and GPU results
        cv::Mat difference;

        cv::absdiff(
            cpuOutput,
            gpuOutput,
            difference);

        double meanDifference =
            cv::mean(difference)[0];

        double speedup =
            gpuTimeMs > 0.0
                ? cpuTimeMs / gpuTimeMs
                : 0.0;

        // Save output images
        std::string cpuPath =
            outputPrefix + "_cpu.png";

        std::string gpuPath =
            outputPrefix + "_gpu.png";

        if (!cv::imwrite(cpuPath, cpuOutput))
        {
            throw std::runtime_error(
                "Could not save CPU output image.");
        }

        if (!cv::imwrite(gpuPath, gpuOutput))
        {
            throw std::runtime_error(
                "Could not save GPU output image.");
        }

        // Save performance data
        std::ofstream csv(
            "results/performance.csv");

        if (!csv.is_open())
        {
            throw std::runtime_error(
                "Could not create performance.csv");
        }

        csv << "image,width,height,cpu_ms,gpu_ms,"
               "speedup,mean_abs_difference\n";

        csv << inputPath << ","
            << grayImage.cols << ","
            << grayImage.rows << ","
            << std::fixed << std::setprecision(4)
            << cpuTimeMs << ","
            << gpuTimeMs << ","
            << speedup << ","
            << meanDifference << "\n";

        csv.close();

        std::cout << "\nCPU time: "
                  << cpuTimeMs << " ms"
                  << std::endl;

        std::cout << "GPU time: "
                  << gpuTimeMs << " ms"
                  << std::endl;

        std::cout << "Speedup: "
                  << speedup << "x"
                  << std::endl;

        std::cout << "Mean absolute difference: "
                  << meanDifference
                  << std::endl;

        std::cout << "\nCPU output: "
                  << cpuPath << std::endl;

        std::cout << "GPU output: "
                  << gpuPath << std::endl;

        std::cout << "Performance data: "
                  << "results/performance.csv"
                  << std::endl;

        std::cout << "\nDenoising completed successfully!"
                  << std::endl;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Error: "
                  << error.what()
                  << std::endl;

        return 1;
    }

    return 0;
}
