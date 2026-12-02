#include <christmas/shooting_star.hpp>

#include <christmas/config.hpp>
#include <christmas/snow_globe.hpp>

#include <algorithm>
#include <cmath>

namespace christmas {

void ShootingStar::setup(const YAML::Node& star) {
    every_ = valueOr(star, "every", 10.0f);
    duration_ = std::max(0.1f, valueOr(star, "duration", duration_));
    height_ = vec2Or(star, "height", height_);
    radius_ = valueOr(star, "radius", radius_);
    travel_ = valueOr(star, "travel", travel_);
    slopeDeg_ = vec2Or(star, "slope_deg", slopeDeg_);
    tail_ = valueOr(star, "tail", tail_);
    size_ = valueOr(star, "size", size_);
    color_ = vec3Or(star, "color", color_);
    brightness_ = valueOr(star, "brightness", brightness_);
}

// One star per `every_` seconds, the first after one full wait
void ShootingStar::build(const EffectFrame& frame, const SnowGlobe& globe, ParticleList& out) const {
    if (every_ <= 0.0f) return;
    const float time = frame.time;
    const unsigned int number = static_cast<unsigned int>(time / every_);
    const float age = time - static_cast<float>(number) * every_;
    // The tail needs a moment to finish crossing after the head has gone
    const float tailTime = duration_ * tail_ / std::max(travel_, 0.01f);
    if (number == 0 || age > duration_ + tailTime) return;

    // Start somewhere over the village; head off in any compass direction, falling as it goes
    const float startAngle = kTwoPi * hash01(number, 11u);
    const float startRadius = radius_ * std::sqrt(hash01(number, 12u));
    const glm::vec3 start(startRadius * std::cos(startAngle),
                          glm::mix(height_.x, height_.y, hash01(number, 13u)),
                          startRadius * std::sin(startAngle));
    const float heading = kTwoPi * hash01(number, 14u);
    const float slope = glm::radians(glm::mix(slopeDeg_.x, slopeDeg_.y, hash01(number, 15u)));
    const glm::vec3 direction(std::cos(heading) * std::cos(slope), -std::sin(slope), std::sin(heading) * std::cos(slope));

    // The head, then the tail behind it: smaller and fainter the further back
    const int kPieces = 36;
    for (int i = 0; i < kPieces; ++i) {
        const float back = static_cast<float>(i) / (kPieces - 1);   // 0 at the head, 1 at the tip of the tail
        const float travelled = travel_ * age / duration_ - tail_ * back;
        if (travelled < 0.0f || travelled > travel_) continue;      // not out yet, or already burnt out
        const float along = travelled / travel_;
        // Flares up quickly, burns out towards the end of its path
        const float glow = glm::smoothstep(0.0f, 0.12f, along) * (1.0f - glm::smoothstep(0.7f, 1.0f, along));
        const float alpha = glow * (1.0f - back) * (1.0f - back);
        if (alpha < 0.01f) continue;
        const glm::vec3 metres = start + direction * travelled;
        if (!globe.contains(metres.x, -metres.z, metres.y, 1.0f)) continue;
        const glm::vec3 village = metres * kCmPerMetre;
        const glm::vec3 color = glm::mix(glm::vec3(1.0f), color_, glm::smoothstep(0.0f, 0.15f, back)) * brightness_;
        addParticle(out, frame.toWorld(village), size_ * (1.0f - 0.8f * back) * frame.worldPerMetre,
            glm::vec4(color, alpha), frame.right, frame.up);
    }
}

} // namespace christmas
