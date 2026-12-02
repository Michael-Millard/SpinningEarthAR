#include <christmas/moon.hpp>

#include <christmas/config.hpp>
#include <christmas/models.hpp>

#include <algorithm>
#include <string>

namespace christmas {

void Moon::setup(const YAML::Node& moon, ModelLibrary& models) {
    model_ = models.getByPath(valueOr(moon, "path", std::string("3d_models/moon.obj")), "Moon");
    if (!model_) return;
    const glm::vec2 at = vec2Or(moon, "at", glm::vec2(-18.0f, 24.0f));
    const glm::vec3 size = model_->boundsMax() - model_->boundsMin();
    const float modelDiameter = std::max(size.x, std::max(size.y, size.z));
    const float diameterCm = valueOr(moon, "diameter", 6.0f) * kCmPerMetre;
    toVillage_ = glm::translate(glm::mat4(1.0f), mapToVillage(at.x, at.y, valueOr(moon, "height", 30.0f)))
        * rotateY(valueOr(moon, "rot", 0.0f))
        * glm::scale(glm::mat4(1.0f), glm::vec3(modelDiameter > 0.0f ? diameterCm / modelDiameter : 1.0f));
    spinDegPerSec_ = valueOr(moon, "spin_deg_per_sec", 0.0f);
    brightness_ = valueOr(moon, "brightness", brightness_);
}

void Moon::update(float time, std::vector<DrawItem>& out) const {
    if (!model_) return;
    const glm::mat4 toVillage = toVillage_ * rotateY(spinDegPerSec_ * time);
    for (Mesh& mesh : model_->meshes()) {
        out.push_back({&mesh, toVillage, glm::mat4(1.0f), brightness_});
    }
}

} // namespace christmas
