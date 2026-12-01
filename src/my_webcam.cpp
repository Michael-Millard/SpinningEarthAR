#include <my_webcam.hpp>

#include <cctype>
#include <cmath>

MyWebcam::MyWebcam(const std::string camName, const std::string deviceName, int frameWidth, int frameHeight, int FPS)
    : camName_(camName), deviceName_(deviceName), frameWidth_(frameWidth), frameHeight_(frameHeight), FPS_(FPS) {
#ifdef __APPLE__
    // macOS has no /dev/video* nodes: cameras are opened by index through AVFoundation.
    // A purely numeric device name selects that index; anything else means the default camera (0).
    int deviceIndex = 0;
    bool numeric = !deviceName_.empty();
    for (char c : deviceName_) {
        if (!std::isdigit(static_cast<unsigned char>(c))) { numeric = false; break; }
    }
    if (numeric) {
        deviceIndex = std::stoi(deviceName_);
    }
    deviceName_ = "camera index " + std::to_string(deviceIndex);
    cap_.open(deviceIndex, cv::CAP_AVFOUNDATION);
#else
    // Open camera with V4L2 backend
    cap_.open(deviceName_, cv::CAP_V4L2);
#endif
    if (!cap_.isOpened()) {
        throw std::runtime_error("Error: Could not open video device " + deviceName_);
    } else {
        std::cout << "Successfully opened video device " << deviceName_
            << " for camera " << camName_ << std::endl;
    }
    cap_.set(cv::CAP_PROP_FRAME_WIDTH, frameWidth_);
    cap_.set(cv::CAP_PROP_FRAME_HEIGHT, frameHeight_);
    cap_.set(cv::CAP_PROP_FPS, FPS_);
#ifndef __APPLE__
    cap_.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M','J','P','G'));
#endif
}

MyWebcam::~MyWebcam() {
    if (cap_.isOpened()) {
        cap_.release();
    }
}

int MyWebcam::readFrame(cv::Mat& frame, std::string& errMsg) {
    // Check if camera is opened
    if (!cap_.isOpened()) {
        errMsg = "Error: Video device " + deviceName_ + " is not opened.";
        return -1;
    }
    // Capture frame
    if (!cap_.read(frame)) {
        errMsg = "Error: Could not read frame from " + camName_;
        return -1;
    }
    // Check valid frame
    if (frame.empty()) {
        errMsg = "Error: Frame is empty from " + camName_;
        return -1;
    }
    // Cameras don't always honour the requested size (e.g. a 16:9-only webcam):
    // centre-crop to the requested aspect ratio, then resize, so the rest of the
    // pipeline always sees frameWidth_ x frameHeight_.
    if (frame.cols != frameWidth_ || frame.rows != frameHeight_) {
        const double targetAspect = static_cast<double>(frameWidth_) / frameHeight_;
        int cropW = frame.cols;
        int cropH = frame.rows;
        if (static_cast<double>(cropW) / cropH > targetAspect) {
            cropW = static_cast<int>(std::lround(cropH * targetAspect));
        } else {
            cropH = static_cast<int>(std::lround(cropW / targetAspect));
        }
        cv::Rect crop((frame.cols - cropW) / 2, (frame.rows - cropH) / 2, cropW, cropH);
        cv::Mat resized;
        cv::resize(frame(crop), resized, cv::Size(frameWidth_, frameHeight_), 0, 0, cv::INTER_AREA);
        frame = resized;
    }
    return 0;
}
