#include <christmas/snow_globe.hpp>

#include <christmas/config.hpp>
#include <christmas/models.hpp>

#include <algorithm>
#include <cmath>
#include <string>

namespace christmas {

SnowGlobe::~SnowGlobe() {
    glDeleteVertexArrays(1, &vao_);
    glDeleteBuffers(1, &vbo_);
}

void SnowGlobe::setup(const YAML::Node& globe, ModelLibrary& models, std::vector<Instance>& instances) {
    enabled_ = valueOr(globe, "enabled", true);
    if (!enabled_) return;
    const float radius = valueOr(globe, "radius", 37.0f) * kCmPerMetre;
    const float groundRadius = std::min(valueOr(globe, "ground_radius", 30.6f) * kCmPerMetre, radius);
    tint_ = vec3Or(globe, "tint", tint_);
    opacity_ = valueOr(globe, "opacity", opacity_);
    rim_ = valueOr(globe, "rim", rim_);
    highlight_ = valueOr(globe, "highlight", highlight_);

    // The base hangs below the snow; lift everything so it stands on the table instead
    lift_ = valueOr(globe, "base_height", 0.0f);
    const std::string baseName = valueOr(globe, "base_model", std::string());
    if (!baseName.empty()) {
        if (Model* base = models.get(baseName)) {
            instances.push_back({base, glm::mat4(1.0f)});
        }
    }

    // The sphere's centre is above the ground by just enough for it to meet the ground
    // in a circle of groundRadius. Rings run from the top of the sphere down to there.
    const float centreHeight = std::sqrt(radius * radius - groundRadius * groundRadius);
    radius_ = radius / kCmPerMetre;
    centreHeight_ = centreHeight / kCmPerMetre;
    const float lowest = std::acos(-centreHeight / radius);     // angle from straight up
    const int kRings = 40;
    const int kSegments = 96;
    auto point = [&](int ring, int segment) {
        const float down = lowest * static_cast<float>(ring) / kRings;
        const float round = 6.28318530718f * static_cast<float>(segment) / kSegments;
        return glm::vec3(std::sin(down) * std::cos(round), std::cos(down), std::sin(down) * std::sin(round));
    };
    std::vector<glm::vec3> data;    // position, normal, position, normal...
    auto push = [&](const glm::vec3& outward) {
        data.push_back(glm::vec3(0.0f, centreHeight, 0.0f) + outward * radius);
        data.push_back(outward);
    };
    for (int ring = 0; ring < kRings; ++ring) {
        for (int segment = 0; segment < kSegments; ++segment) {
            const glm::vec3 a = point(ring, segment), b = point(ring + 1, segment);
            const glm::vec3 c = point(ring + 1, segment + 1), d = point(ring, segment + 1);
            push(a); push(b); push(c);
            push(a); push(c); push(d);
        }
    }
    vertexCount_ = static_cast<int>(data.size() / 2);
    glGenVertexArrays(1, &vao_);
    glGenBuffers(1, &vbo_);
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER, data.size() * sizeof(glm::vec3), data.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 2 * sizeof(glm::vec3), (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 2 * sizeof(glm::vec3), (void*)sizeof(glm::vec3));
    glBindVertexArray(0);

    shader_ = std::make_unique<Shader>("shaders/globe.vs", "shaders/globe.fs");
}

bool SnowGlobe::contains(float x, float y, float height, float margin) const {
    if (!enabled_) return true;
    const float reach = radius_ - margin;
    const float up = height - centreHeight_;
    return x * x + y * y + up * up < reach * reach;
}

// Tested against the village's depth, so the far wall is hidden behind buildings, but
// writes none of its own.
void SnowGlobe::draw(const glm::mat4& view, const glm::mat4& projection, const glm::mat4& villageToWorld) {
    if (!enabled_ || !shader_) return;
    const glm::mat3 rotation(villageToWorld);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);    // both the near and the far wall
    shader_->use();
    shader_->setMat4("model", villageToWorld);
    shader_->setMat4("view", view);
    shader_->setMat4("projection", projection);
    shader_->setVec3("cameraPos", glm::vec3(glm::inverse(view)[3]));
    shader_->setVec3("tint", tint_);
    shader_->setFloat("opacity", opacity_);
    shader_->setFloat("rim", rim_);
    shader_->setFloat("highlight", highlight_);
    // Two pretend room lights, fixed to the village so the reflections stay put on the glass
    shader_->setVec3("lightA", glm::normalize(rotation * glm::vec3(-0.55f, 0.75f, 0.55f)));
    shader_->setVec3("lightB", glm::normalize(rotation * glm::vec3(0.7f, 0.5f, 0.35f)));
    glBindVertexArray(vao_);
    glDrawArrays(GL_TRIANGLES, 0, vertexCount_);
    glBindVertexArray(0);
    glEnable(GL_CULL_FACE);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
}

} // namespace christmas
