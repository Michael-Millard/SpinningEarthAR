#include <christmas/skaters.hpp>

#include <christmas/config.hpp>
#include <christmas/models.hpp>

#include <algorithm>
#include <cmath>
#include <string>

namespace christmas {

void Skaters::setup(const YAML::Node& skaters, ModelLibrary& models) {
    centre_ = vec2Or(skaters, "centre", centre_);
    inner_ = valueOr(skaters, "inner_radius", inner_);
    outer_ = valueOr(skaters, "outer_radius", outer_);
    startDeg_ = valueOr(skaters, "start_deg", startDeg_);
    endDeg_ = valueOr(skaters, "end_deg", endDeg_);
    height_ = valueOr(skaters, "height", height_);
    swayDeg_ = valueOr(skaters, "sway_deg", swayDeg_);
    stride_ = std::max(0.1f, valueOr(skaters, "stride", stride_));
    if (!skaters["list"]) return;
    for (const auto& item : skaters["list"]) {
        Model* model = models.get(item["model"].as<std::string>());
        if (!model) continue;
        const float index = static_cast<float>(skaters_.size());
        skaters_.push_back({model, valueOr(item, "speed", 3.0f), valueOr(item, "lane", 0.0f),
            valueOr(item, "start", 0.0f), valueOr(item, "scale", 1.0f), 0.31f * index});
    }
}

glm::mat4 Skaters::skaterToVillage(const Skater& skater, float time) const {
    const float mid = (inner_ + outer_) * 0.5f;
    const float half = (outer_ - inner_) * 0.5f;
    const float a0 = glm::radians(startDeg_);
    const float a1 = glm::radians(endDeg_);

    // The loop's centre line, in four pieces
    const float outerLength = outer_ * (a1 - a0);
    const float turnLength = kPi * half;
    const float innerLength = inner_ * (a1 - a0);
    const float total = outerLength + innerLength + 2.0f * turnLength;
    float s = std::fmod(skater.start * total + skater.speed * time, total);
    if (s < 0.0f) s += total;

    // Point on the centre line, direction of travel, and the direction away from the
    // inside of the loop (which is where a positive lane offset goes)
    glm::vec2 point, travel, outside;
    auto radial = [](float a) { return glm::vec2(std::cos(a), std::sin(a)); };
    auto tangent = [](float a) { return glm::vec2(-std::sin(a), std::cos(a)); };
    if (s < outerLength) {
        const float a = a0 + s / outer_;
        point = radial(a) * outer_;
        travel = tangent(a);
        outside = radial(a);
    } else if (s < outerLength + turnLength) {
        const float b = (s - outerLength) / half;
        outside = radial(a1) * std::cos(b) + tangent(a1) * std::sin(b);
        point = radial(a1) * mid + outside * half;
        travel = -radial(a1) * std::sin(b) + tangent(a1) * std::cos(b);
    } else if (s < outerLength + turnLength + innerLength) {
        const float a = a1 - (s - outerLength - turnLength) / inner_;
        point = radial(a) * inner_;
        travel = -tangent(a);
        outside = -radial(a);
    } else {
        const float b = (s - outerLength - turnLength - innerLength) / half;
        outside = -radial(a0) * std::cos(b) - tangent(a0) * std::sin(b);
        point = radial(a0) * mid + outside * half;
        travel = radial(a0) * std::sin(b) - tangent(a0) * std::cos(b);
    }

    // Skating sways from one foot to the other: lean, and drift a little to that side
    const float sway = std::sin(2.0f * kPi * (time / stride_ + skater.phase));
    const glm::vec2 at = centre_ + point + outside * (skater.lane + 0.25f * sway);

    // Models face +Z; map north is -Z in village space
    const float yaw = glm::degrees(std::atan2(travel.x, -travel.y));
    return glm::translate(glm::mat4(1.0f), mapToVillage(at.x, at.y, height_))
        * rotateY(yaw)
        * glm::rotate(glm::mat4(1.0f), glm::radians(swayDeg_ * sway), glm::vec3(0.0f, 0.0f, 1.0f))
        * glm::scale(glm::mat4(1.0f), glm::vec3(skater.scale));
}

void Skaters::update(float time, std::vector<DrawItem>& out) const {
    for (const Skater& skater : skaters_) {
        const glm::mat4 toVillage = skaterToVillage(skater, time);
        for (Mesh& mesh : skater.model->meshes()) {
            out.push_back({&mesh, toVillage, glm::mat4(1.0f)});
        }
    }
}

} // namespace christmas
