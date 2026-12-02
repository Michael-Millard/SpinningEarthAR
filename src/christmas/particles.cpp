#include <christmas/particles.hpp>

#include <cstddef>

namespace christmas {

void addParticle(ParticleList& out, const glm::vec3& worldPos, float worldSize, const glm::vec4& color,
                 const glm::vec3& right, const glm::vec3& up) {
    const glm::vec3 r = right * (worldSize * 0.5f);
    const glm::vec3 u = up * (worldSize * 0.5f);
    const ParticleVertex corners[4] = {
        {worldPos - r - u, {-1.0f, -1.0f}, color, worldPos},
        {worldPos + r - u, {1.0f, -1.0f}, color, worldPos},
        {worldPos + r + u, {1.0f, 1.0f}, color, worldPos},
        {worldPos - r + u, {-1.0f, 1.0f}, color, worldPos},
    };
    for (int index : {0, 1, 2, 0, 2, 3}) {
        out.push_back(corners[index]);
    }
}

ParticleBatch::ParticleBatch() : shader_("shaders/particle.vs", "shaders/particle.fs") {
    glGenVertexArrays(1, &vao_);
    glGenBuffers(1, &vbo_);
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(ParticleVertex), (void*)offsetof(ParticleVertex, position));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(ParticleVertex), (void*)offsetof(ParticleVertex, uv));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(ParticleVertex), (void*)offsetof(ParticleVertex, color));
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 3, GL_FLOAT, GL_FALSE, sizeof(ParticleVertex), (void*)offsetof(ParticleVertex, centre));
    glBindVertexArray(0);
}

ParticleBatch::~ParticleBatch() {
    glDeleteVertexArrays(1, &vao_);
    glDeleteBuffers(1, &vbo_);
}

void ParticleBatch::begin(const glm::mat4& view, const glm::mat4& projection) {
    shader_.use();
    shader_.setMat4("view", view);
    shader_.setMat4("projection", projection);
    // Sizes in pixels depend on what is being drawn into: the window, or the smaller bloom image
    GLint viewport[4];
    glGetIntegerv(GL_VIEWPORT, viewport);
    shader_.setVec2("viewportSize", static_cast<float>(viewport[2]), static_cast<float>(viewport[3]));
    shader_.setFloat("minPixels", minPixels_);
}

void ParticleBatch::draw(const ParticleList& vertices, float softness) {
    if (vertices.empty()) return;
    shader_.setFloat("softness", softness);
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(ParticleVertex), vertices.data(), GL_STREAM_DRAW);
    glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(vertices.size()));
    glBindVertexArray(0);
}

} // namespace christmas
