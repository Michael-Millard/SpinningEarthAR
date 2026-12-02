#include <christmas/snow.hpp>

#include <christmas/config.hpp>
#include <christmas/snow_globe.hpp>

#include <cmath>

namespace christmas {

void Snow::setup(const YAML::Node& snow) {
    const int flakes = valueOr(snow, "count", 1400);
    if (flakes <= 0) return;
    centre_ = vec2Or(snow, "centre", centre_);
    top_ = valueOr(snow, "top", top_);
    sway_ = valueOr(snow, "sway", sway_);
    opacity_ = valueOr(snow, "opacity", opacity_);
    color_ = vec3Or(snow, "color", color_);
    const float radius = valueOr(snow, "radius", 30.0f);
    const float speed = valueOr(snow, "fall_speed", 2.2f);
    const float size = valueOr(snow, "size", 0.16f);

    // A fixed, repeatable scatter: the same flakes every run
    unsigned int seed = 20261201u;
    auto random01 = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<float>(seed >> 8) / 16777216.0f;
    };
    flakes_.reserve(flakes);
    for (int i = 0; i < flakes; ++i) {
        // Square root spreads the flakes evenly over the disc rather than bunching at the centre
        const float r = radius * std::sqrt(random01());
        const float a = 6.28318530718f * random01();
        Flake flake;
        flake.at = glm::vec2(r * std::cos(a), r * std::sin(a));
        flake.startHeight = random01();
        flake.speed = speed * (0.7f + 0.6f * random01());
        flake.size = size * (0.6f + 0.8f * random01());
        flake.phase = 6.28318530718f * random01();
        flakes_.push_back(flake);
    }
}

void Snow::build(const EffectFrame& frame, const SnowGlobe& globe, ParticleList& out) const {
    const float time = frame.time;
    for (const Flake& flake : flakes_) {
        const float fallen = std::fmod(flake.startHeight + flake.speed * time / top_, 1.0f);
        const float height = top_ * (1.0f - fallen);
        const glm::vec2 sway(std::sin(time * 0.9f + flake.phase), std::cos(time * 0.7f + flake.phase * 1.3f));
        const glm::vec2 at = centre_ + flake.at + sway * sway_;
        if (!globe.contains(at.x, at.y, height)) continue;      // no snow outside the glass
        // Fade in at the top and out just above the ground rather than popping
        const float fade = glm::smoothstep(0.0f, 0.08f, fallen) * (1.0f - glm::smoothstep(0.96f, 1.0f, fallen));
        addParticle(out, frame.toWorld(mapToVillage(at.x, at.y, height)), flake.size * frame.worldPerMetre,
            glm::vec4(color_, opacity_ * fade), frame.right, frame.up);
    }
}

} // namespace christmas
