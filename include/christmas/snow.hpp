#ifndef CHRISTMAS_SNOW_HPP
#define CHRISTMAS_SNOW_HPP

#include <christmas/common.hpp>
#include <christmas/particles.hpp>

#include <vector>

namespace YAML { class Node; }

namespace christmas {

class SnowGlobe;

// Falling snow. Each flake falls down its own column and wraps round to the top, so where
// it is depends only on the time.
class Snow {
public:
    void setup(const YAML::Node& snow);

    bool empty() const { return flakes_.empty(); }
    // Adds this moment's flakes to `out`, leaving out any that would be outside the glass
    void build(const EffectFrame& frame, const SnowGlobe& globe, ParticleList& out) const;

private:
    struct Flake {
        glm::vec2 at;           // metres from the snow's centre
        float startHeight;      // 0..1 of the fall at time 0
        float speed;            // metres per second
        float size;             // metres
        float phase;
    };
    std::vector<Flake> flakes_;
    glm::vec2 centre_{0.0f};
    float top_ = 26.0f;         // metres: the height flakes start from
    float sway_ = 0.5f;
    float opacity_ = 0.85f;
    glm::vec3 color_{0.85f, 0.90f, 1.0f};
};

} // namespace christmas

#endif // CHRISTMAS_SNOW_HPP
