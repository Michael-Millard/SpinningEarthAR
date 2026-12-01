#ifndef MY_MARKER_HPP
#define MY_MARKER_HPP

#include <glm/glm.hpp>
#include <opencv2/core.hpp>

#include <memory>
#include <string>

struct MarkerSettings {
    std::string dictionary{"6x6_250"};  // ArUco dictionary: "<bits>x<bits>_<count>", e.g. 4x4_50, 6x6_250
    int id{30};                         // Which marker in that dictionary to follow
    float sideMetres{0.2f};             // Printed side length of the marker's black square
    float cameraFovDeg{55.0f};          // Horizontal field of view of the webcam frame (an estimate until calibrated)
    float smoothingSeconds{0.08f};      // Time constant of the pose filter; 0 turns smoothing off
    float holdSeconds{0.4f};            // Keep the last pose this long after the marker is lost
};

// Finds one printed ArUco marker in the webcam frame and works out where the camera is
// relative to it.
//
// "Marker space" is in metres with the origin at the centre of the marker: x to the right
// and y to the top of the marker as printed, z out of the page towards the viewer.
class MarkerTracker {
public:
    explicit MarkerTracker(const MarkerSettings& settings);
    ~MarkerTracker();

    // False if this build's OpenCV has no ArUco detector (older than 4.7)
    static bool available();

    // Look for the marker in a BGR frame. Returns true while there is a pose to draw with,
    // which includes a short hold after the marker drops out of view.
    bool update(const cv::Mat& frame, float deltaTime);

    // Marker space -> OpenGL camera space (x right, y up, looking down -z)
    const glm::mat4& view() const { return view_; }

    // OpenGL projection matching the webcam's lens, so drawn objects line up with the feed
    glm::mat4 projection(float nearPlane, float farPlane) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    MarkerSettings settings_;
    glm::mat4 view_{1.0f};
    cv::Size frameSize_{0, 0};
};

#endif // MY_MARKER_HPP
