#ifndef CHRISTMAS_MOON_HPP
#define CHRISTMAS_MOON_HPP

#include <christmas/common.hpp>

#include <vector>

namespace YAML { class Node; }

namespace christmas {

class ModelLibrary;

// The moon: a bright textured ball in the sky
class Moon {
public:
    void setup(const YAML::Node& moon, ModelLibrary& models);

    // Adds this moment's moon to `out`
    void update(float time, std::vector<DrawItem>& out) const;

private:
    Model* model_ = nullptr;
    glm::mat4 toVillage_{1.0f};
    float spinDegPerSec_ = 0.0f;
    float brightness_ = 0.8f;
};

} // namespace christmas

#endif // CHRISTMAS_MOON_HPP
