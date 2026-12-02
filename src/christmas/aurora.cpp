#include <christmas/aurora.hpp>

#include <christmas/config.hpp>

namespace christmas {

Aurora::~Aurora() {
    glDeleteVertexArrays(1, &vao_);
    glDeleteBuffers(1, &vbo_);
}

void Aurora::setup(const YAML::Node& aurora) {
    if (valueOr(aurora, "strength", 0.0f) <= 0.0f) return;
    strength_ = valueOr(aurora, "strength", strength_);
    centre_ = vec2Or(aurora, "centre", centre_);
    lowColor_ = vec3Or(aurora, "low_color", lowColor_);
    highColor_ = vec3Or(aurora, "high_color", highColor_);
    if (aurora["ribbons"]) {
        float phase = 0.0f;
        for (const auto& item : aurora["ribbons"]) {
            ribbons_.push_back({valueOr(item, "radius", 27.0f), valueOr(item, "start_deg", 20.0f),
                valueOr(item, "end_deg", 160.0f), valueOr(item, "base_height", 20.0f),
                valueOr(item, "height", 12.0f), phase});
            phase += 2.1f;
        }
    }
    shader_ = std::make_unique<Shader>("shaders/aurora.vs", "shaders/aurora.fs");

    // A grid of (u, v) points as triangles; the vertex shader bends it into a curtain
    const int kColumns = 160;
    const int kRows = 6;
    std::vector<glm::vec2> grid;
    for (int col = 0; col < kColumns; ++col) {
        for (int row = 0; row < kRows; ++row) {
            const float u0 = static_cast<float>(col) / kColumns, u1 = static_cast<float>(col + 1) / kColumns;
            const float v0 = static_cast<float>(row) / kRows, v1 = static_cast<float>(row + 1) / kRows;
            grid.insert(grid.end(), {{u0, v0}, {u1, v0}, {u1, v1}, {u0, v0}, {u1, v1}, {u0, v1}});
        }
    }
    vertexCount_ = static_cast<int>(grid.size());
    glGenVertexArrays(1, &vao_);
    glGenBuffers(1, &vbo_);
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER, grid.size() * sizeof(glm::vec2), grid.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(glm::vec2), (void*)0);
    glBindVertexArray(0);
}

void Aurora::draw(const EffectFrame& frame) {
    if (!shader_) return;
    glBlendFunc(GL_ONE, GL_ONE);
    shader_->use();
    shader_->setMat4("model", frame.villageToWorld);
    shader_->setMat4("view", frame.view);
    shader_->setMat4("projection", frame.projection);
    shader_->setFloat("time", frame.time);
    shader_->setFloat("strength", strength_);
    shader_->setVec3("lowColor", lowColor_);
    shader_->setVec3("highColor", highColor_);
    const glm::vec3 centre = mapToVillage(centre_.x, centre_.y);
    shader_->setVec2("centre", centre.x, centre.z);
    glBindVertexArray(vao_);
    for (const Ribbon& ribbon : ribbons_) {
        shader_->setFloat("phase", ribbon.phase);
        shader_->setFloat("radius", ribbon.radius * kCmPerMetre);
        shader_->setVec2("angles", glm::radians(ribbon.startDeg), glm::radians(ribbon.endDeg));
        shader_->setFloat("baseHeight", ribbon.baseHeight * kCmPerMetre);
        shader_->setFloat("height", ribbon.height * kCmPerMetre);
        glDrawArrays(GL_TRIANGLES, 0, vertexCount_);
    }
    glBindVertexArray(0);
}

} // namespace christmas
