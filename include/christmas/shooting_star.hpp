#ifndef CHRISTMAS_SHOOTING_STAR_HPP
#define CHRISTMAS_SHOOTING_STAR_HPP

#include <christmas/common.hpp>
#include <christmas/particles.hpp>

namespace YAML { class Node; }

namespace christmas {

class SnowGlobe;

// Every so often a bright streak crosses the sky on a downward diagonal. Where each one
// starts, which way it goes and how steeply it falls are picked afresh, but repeatably:
// star number n is always the same star.
class ShootingStar {
public:
    void setup(const YAML::Node& star);

    bool enabled() const { return every_ > 0.0f; }
    // Adds the star, if one is crossing at this moment, to `out`. It burns out at the glass.
    void build(const EffectFrame& frame, const SnowGlobe& globe, ParticleList& out) const;

private:
    float every_ = 0.0f;                // seconds between stars; 0 turns them off
    float duration_ = 1.1f;             // seconds each one lasts
    glm::vec2 height_{30.0f, 40.0f};    // metres: where it starts, somewhere in this range
    float radius_ = 26.0f;              // metres from the centre it can start
    float travel_ = 30.0f;              // metres it covers
    glm::vec2 slopeDeg_{18.0f, 40.0f};  // how steeply it falls, somewhere in this range
    float tail_ = 9.0f;                 // metres
    float size_ = 0.9f;                 // metres across at the head
    glm::vec3 color_{0.60f, 0.85f, 1.0f};
    float brightness_ = 1.8f;
};

} // namespace christmas

#endif // CHRISTMAS_SHOOTING_STAR_HPP
