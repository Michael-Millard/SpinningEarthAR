#ifndef CHRISTMAS_AURORA_HPP
#define CHRISTMAS_AURORA_HPP

#include <christmas/common.hpp>
#include <my_shader.hpp>

#include <memory>
#include <vector>

namespace YAML { class Node; }

namespace christmas {

// The northern lights: wavy curtains of light, each an arc of a circle in the sky
class Aurora {
public:
    Aurora() = default;
    ~Aurora();
    Aurora(const Aurora&) = delete;
    Aurora& operator=(const Aurora&) = delete;

    void setup(const YAML::Node& aurora);
    bool enabled() const { return shader_ != nullptr; }

    // Light that adds to whatever is behind it. Expects blending on, and depth writes and
    // face culling off; changes the blend function and the shader in use.
    void draw(const EffectFrame& frame);

private:
    struct Ribbon {
        float radius;       // metres
        float startDeg;
        float endDeg;
        float baseHeight;   // metres
        float height;       // metres
        float phase;
    };
    std::vector<Ribbon> ribbons_;
    std::unique_ptr<Shader> shader_;
    unsigned int vao_ = 0;
    unsigned int vbo_ = 0;
    int vertexCount_ = 0;
    glm::vec2 centre_{0.0f};
    float strength_ = 0.5f;
    glm::vec3 lowColor_{0.20f, 1.0f, 0.55f};
    glm::vec3 highColor_{0.55f, 0.30f, 0.95f};
};

} // namespace christmas

#endif // CHRISTMAS_AURORA_HPP
