#ifndef MY_RECORDER_HPP
#define MY_RECORDER_HPP

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include <string>

// Records what is on screen to a video file. Call start(), then capture() once per
// rendered frame (after drawing, before swapping buffers), then stop().
//
// The render loop doesn't run at a steady rate, so capture() repeats or skips frames as
// needed to keep the video playing back at real speed.
class Recorder {
public:
    Recorder(const std::string& directory, double fps) : directory_(directory), fps_(fps) {}
    ~Recorder() { stop(); }

    bool isRecording() const { return writer_.isOpened(); }

    // Starts a new timestamped file in the directory, sized to the framebuffer
    bool start(int width, int height, double now);

    // Reads the current framebuffer and adds it to the video
    void capture(int width, int height, double now);

    void stop();

private:
    std::string directory_;
    double fps_;
    cv::VideoWriter writer_;
    std::string path_;
    cv::Size size_;
    cv::Mat pixels_;
    cv::Mat frame_;
    double startTime_ = 0.0;
    long framesWritten_ = 0;
};

#endif // MY_RECORDER_HPP
