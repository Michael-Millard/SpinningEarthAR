#include <christmas/common.hpp>

#include <cmath>

namespace christmas {

float hash01(unsigned int a, unsigned int b) {
    unsigned int n = a * 374761393u + b * 668265263u + 0x9e3779b9u;
    n = (n ^ (n >> 13)) * 1274126177u;
    n ^= n >> 16;
    return static_cast<float>(n & 0xffffffu) / 16777216.0f;
}

float furthestHit(const Mesh& mesh, const glm::vec3& origin, const glm::vec3& dir) {
    float furthest = -1.0f;
    for (size_t i = 0; i + 2 < mesh.indices_.size(); i += 3) {
        const glm::vec3& a = mesh.vertices_[mesh.indices_[i]].position;
        const glm::vec3 edge1 = mesh.vertices_[mesh.indices_[i + 1]].position - a;
        const glm::vec3 edge2 = mesh.vertices_[mesh.indices_[i + 2]].position - a;
        // Moller-Trumbore ray/triangle intersection
        const glm::vec3 p = glm::cross(dir, edge2);
        const float det = glm::dot(edge1, p);
        if (std::fabs(det) < 1e-8f) continue;
        const glm::vec3 s = origin - a;
        const float u = glm::dot(s, p) / det;
        if (u < 0.0f || u > 1.0f) continue;
        const glm::vec3 q = glm::cross(s, edge1);
        const float v = glm::dot(dir, q) / det;
        if (v < 0.0f || u + v > 1.0f) continue;
        const float t = glm::dot(edge2, q) / det;
        if (t > furthest) furthest = t;
    }
    return furthest;
}

EffectFrame::EffectFrame(const glm::mat4& view, const glm::mat4& projection,
                         const glm::mat4& villageToWorld, float time)
    : view(view), projection(projection), villageToWorld(villageToWorld), time(time) {
    const glm::mat4 cameraToWorld = glm::inverse(view);
    right = glm::normalize(glm::vec3(cameraToWorld[0]));
    up = glm::normalize(glm::vec3(cameraToWorld[1]));
    cameraPos = glm::vec3(cameraToWorld[3]);
    worldPerMetre = glm::length(glm::vec3(villageToWorld[0])) * kCmPerMetre;
}

} // namespace christmas
