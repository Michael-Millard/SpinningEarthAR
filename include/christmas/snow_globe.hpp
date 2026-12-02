#ifndef CHRISTMAS_SNOW_GLOBE_HPP
#define CHRISTMAS_SNOW_GLOBE_HPP

#include <christmas/common.hpp>
#include <my_shader.hpp>

#include <memory>
#include <vector>

namespace YAML { class Node; }

namespace christmas {

class ModelLibrary;

// A glass sphere over the whole village, standing on a base. The village is lifted by the
// height of the base so that the base, not the snow, sits on the table.
class SnowGlobe {
public:
    SnowGlobe() = default;
    ~SnowGlobe();
    SnowGlobe(const SnowGlobe&) = delete;
    SnowGlobe& operator=(const SnowGlobe&) = delete;

    // Builds the glass (a sphere cut off at the ground) and adds the base to `instances`
    void setup(const YAML::Node& globe, ModelLibrary& models, std::vector<Instance>& instances);

    bool enabled() const { return enabled_; }
    float lift() const { return lift_; }    // metres the village is raised by

    // True if a point (map x, y and height, in metres) is inside the glass, or there is no globe
    bool contains(float x, float y, float height, float margin = 0.5f) const;

    // The glass goes on last, over everything inside it
    void draw(const glm::mat4& view, const glm::mat4& projection, const glm::mat4& villageToWorld);

private:
    bool enabled_ = false;
    std::unique_ptr<Shader> shader_;
    unsigned int vao_ = 0;
    unsigned int vbo_ = 0;
    int vertexCount_ = 0;
    float lift_ = 0.0f;             // metres
    float radius_ = 0.0f;           // metres
    float centreHeight_ = 0.0f;     // metres above the snow
    glm::vec3 tint_{0.80f, 0.90f, 1.0f};
    float opacity_ = 0.04f;
    float rim_ = 0.45f;
    float highlight_ = 0.8f;
};

} // namespace christmas

#endif // CHRISTMAS_SNOW_GLOBE_HPP
