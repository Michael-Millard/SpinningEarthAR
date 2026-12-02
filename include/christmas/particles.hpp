#ifndef CHRISTMAS_PARTICLES_HPP
#define CHRISTMAS_PARTICLES_HPP

#include <my_shader.hpp>

#include <glm/glm.hpp>

#include <vector>

namespace christmas {

// Camera-facing dots (snow, smoke, fairy lights, sparkles): rebuilt every frame as a list
// of triangles in world space and drawn in one go.
struct ParticleVertex {
    glm::vec3 position;     // world space
    glm::vec2 uv;
    glm::vec4 color;
};
using ParticleList = std::vector<ParticleVertex>;

// Adds one dot. `right` and `up` are the camera's, so that the dot faces it.
void addParticle(ParticleList& out, const glm::vec3& worldPos, float worldSize, const glm::vec4& color,
                 const glm::vec3& right, const glm::vec3& up);

// The shader and vertex buffer that particle lists are drawn with
class ParticleBatch {
public:
    ParticleBatch();
    ~ParticleBatch();
    ParticleBatch(const ParticleBatch&) = delete;
    ParticleBatch& operator=(const ParticleBatch&) = delete;

    // Switches to the particle shader. Blending is the caller's to set up.
    void begin(const glm::mat4& view, const glm::mat4& projection);
    // Between begin() and the next shader change. `softness` is how far in from the edge
    // a dot fades out: near 0 for hard edges, near 1 for a soft blob.
    void draw(const ParticleList& vertices, float softness);

private:
    Shader shader_;
    unsigned int vao_ = 0;
    unsigned int vbo_ = 0;
};

} // namespace christmas

#endif // CHRISTMAS_PARTICLES_HPP
