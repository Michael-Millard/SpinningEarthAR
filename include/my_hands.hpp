#ifndef MY_HANDS_HPP
#define MY_HANDS_HPP

#include <opencv2/imgproc.hpp>
#include <opencv2/core.hpp>
#ifndef __APPLE__
#include <opencv2/dnn.hpp>
#endif
#include <vector>
#include <string>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <iostream>

struct HandResult {
    cv::Rect roi;          // detection ROI in image coords
    float score = 0.0f;    // detection confidence
    cv::Point2f palm;      // palm centre in image coords (anchor point for the globe)
};

// Hand tracker with two backends behind one interface:
//   - macOS: Apple Vision hand-pose (src/my_hands_vision.mm), no model file needed
//   - other: YOLO ONNX detector through OpenCV DNN (src/my_hands.cpp)
class HandTracker {
public:
    HandTracker();
    ~HandTracker();
    HandTracker(const HandTracker&) = delete;
    HandTracker& operator=(const HandTracker&) = delete;

    // Prepare the detector. detectorOnnxPath/detectorInput are ignored on macOS.
    bool load(const std::string& detectorOnnxPath,
              int detectorInput,
              bool applySmoothing,
              std::string& err);

    // Ask for GPU inference where the backend supports it (CUDA on the YOLO
    // backend; Vision picks its own hardware, so this is a no-op on macOS).
    void preferGpu();

    // Run detection on a BGR frame; returns hands
    std::vector<HandResult> infer(const cv::Mat& frameBGR);

private:
#ifdef __APPLE__
    struct Impl;
    Impl* impl_ = nullptr;
#else
    // DNN
    cv::dnn::Net detNet_;

    // Input sizes
    int detSize_ = 640;   // YOLO input (square)

    // Smoothing state
    float smoothingAlpha_ = 0.3f; // Smoothing factor for EMA
    std::vector<cv::Rect> smoothedRois_; // Smoothed ROIs

    // Pipeline steps
    std::vector<HandResult> runPalmDetector_(const cv::Mat& frameBGR);
#endif

    bool applySmoothing_ = true; // Whether to apply smoothing
};

#endif // MY_HANDS_HPP
