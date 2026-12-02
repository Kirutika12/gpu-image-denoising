
#include <opencv2/opencv.hpp>

void denoiseCPU(
    const cv::Mat &input,
    cv::Mat &output,
    int kernelSize)
{
    cv::GaussianBlur(
        input,
        output,
        cv::Size(kernelSize, kernelSize),
        0.0,
        0.0,
        cv::BORDER_REPLICATE);
}
