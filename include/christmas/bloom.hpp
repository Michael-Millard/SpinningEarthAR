#ifndef CHRISTMAS_BLOOM_HPP
#define CHRISTMAS_BLOOM_HPP

#include <my_shader.hpp>

#include <functional>
#include <memory>

namespace YAML { class Node; }

namespace christmas {

// The soft halo around everything that glows. The glowing parts are drawn alone into a
// small off-screen image, which is blurred and added over the frame.
class Bloom {
public:
    Bloom() = default;
    ~Bloom();
    Bloom(const Bloom&) = delete;
    Bloom& operator=(const Bloom&) = delete;

    // Reads `bloom_strength`, `bloom_spread` and `bloom_passes` from the scene config
    void configure(const YAML::Node& config);
    bool enabled() const { return strength_ > 0.0f; }

    // Adds the halo to the framebuffer that is bound when this is called. `drawGlow` must
    // draw the glowing parts at full brightness and everything else black, so that solid
    // objects still hide the glow behind them.
    void render(const std::function<void()>& drawGlow);

private:
    void resizeTargets(int width, int height);

    float strength_ = 0.0f;     // 0 turns the halo off
    float spread_ = 1.0f;
    int passes_ = 3;
    std::unique_ptr<Shader> shader_;
    // Render targets, a fraction of the window's resolution
    unsigned int fbo_[2] = {0, 0};
    unsigned int tex_[2] = {0, 0};
    unsigned int depth_ = 0;
    unsigned int fullscreenVao_ = 0;
    int width_ = 0;
    int height_ = 0;
};

} // namespace christmas

#endif // CHRISTMAS_BLOOM_HPP
