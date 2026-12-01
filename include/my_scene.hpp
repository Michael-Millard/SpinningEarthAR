#ifndef MY_SCENE_HPP
#define MY_SCENE_HPP

#include <glm/glm.hpp>
#include <opencv2/core.hpp>

// Everything a scene needs to draw one frame
struct FrameContext {
    float deltaTime = 0.0f;         // Seconds since the previous frame
    float elapsedTime = 0.0f;       // Seconds since the app started
    glm::mat4 view{1.0f};
    glm::mat4 projection{1.0f};
    glm::vec3 viewPos{0.0f};        // Virtual camera position (world space)
    glm::vec3 anchorPos{0.0f};      // Where the scene is anchored in the world (follows the hand)
    const cv::Mat* cameraFrame = nullptr;   // Latest webcam frame (BGR), or null when there isn't one
};

// A scene is whatever gets drawn over the webcam feed. The app owns the window, webcam and
// hand tracking, and hands the scene an anchor point and the webcam frame each frame.
class Scene {
public:
    virtual ~Scene() = default;
    virtual const char* name() const = 0;
    virtual void render(const FrameContext& frame) = 0;

    // How the webcam feed behind the scene is graded: a colour multiplier and a
    // saturation (1 = unchanged). A night scene darkens and cools the feed.
    virtual glm::vec3 backgroundTint() const { return glm::vec3(1.0f); }
    virtual float backgroundSaturation() const { return 1.0f; }
};

#endif // MY_SCENE_HPP
