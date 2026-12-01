#include <my_recorder.hpp>

#include <glad/glad.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <ctime>
#include <filesystem>
#include <iostream>

bool Recorder::start(int width, int height, double now) {
    if (isRecording()) return true;

    std::error_code ec;
    std::filesystem::create_directories(directory_, ec);

    char stamp[32];
    const std::time_t t = std::time(nullptr);
    std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&t));
    path_ = (std::filesystem::path(directory_) / (std::string("recording_") + stamp + ".mp4")).string();

    // Video encoders want even dimensions
    size_ = cv::Size(width & ~1, height & ~1);

    // H.264 where the platform's encoder offers it, otherwise plain MPEG-4
    for (const char* codec : {"avc1", "mp4v"}) {
        writer_.open(path_, cv::VideoWriter::fourcc(codec[0], codec[1], codec[2], codec[3]), fps_, size_, true);
        if (writer_.isOpened()) break;
    }
    if (!writer_.isOpened()) {
        std::cerr << "Recording: could not open " << path_ << " for writing" << std::endl;
        return false;
    }
    startTime_ = now;
    framesWritten_ = 0;
    std::cout << "Recording started: " << path_ << std::endl;
    return true;
}

void Recorder::capture(int width, int height, double now) {
    if (!isRecording()) return;

    // How many frames the video should hold by now. If rendering is ahead of that, skip
    // this frame; if it has fallen behind, repeat this one to catch up.
    const long due = static_cast<long>((now - startTime_) * fps_) + 1;
    if (framesWritten_ >= due) return;

    pixels_.create(height, width, CV_8UC3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_BGR, GL_UNSIGNED_BYTE, pixels_.data);
    cv::flip(pixels_, frame_, 0);   // OpenGL rows run bottom-to-top
    if (frame_.size() != size_) {
        // The window was resized mid-recording (or had an odd dimension)
        cv::resize(frame_, frame_, size_, 0, 0, cv::INTER_AREA);
    }

    // Never repeat more than a few at once, so one long stall can't freeze the app
    const long repeats = std::min(due - framesWritten_, 5L);
    for (long i = 0; i < repeats; ++i) {
        writer_.write(frame_);
    }
    framesWritten_ = std::max(framesWritten_ + repeats, due);
}

void Recorder::stop() {
    if (!isRecording()) return;
    writer_.release();
    std::cout << "Recording saved: " << path_ << std::endl;
}
