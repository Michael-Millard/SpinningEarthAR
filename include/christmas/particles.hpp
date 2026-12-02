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
    glm::vec2 uv;           // -1..1 across a dot; (0, 0) for anything that isn't one (the sleigh's ropes)
    glm::vec4 color;
    glm::vec3 centre{0.0f}; // of the dot this corner belongs to, world space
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

    // Dots that would be smaller than this many pixels across are drawn this size and
    // fainter instead, so that tiny ones don't flicker as they move. 0 turns it off.
    void setMinPixels(float pixels) { minPixels_ = pixels; }

    // Switches to the particle shader. Blending is the caller's to set up.
    void begin(const glm::mat4& view, const glm::mat4& projection);
    // Between begin() and the next shader change. `softness` is how far in from the edge
    // a dot fades out: near 0 for hard edges, near 1 for a soft blob.
    void draw(const ParticleList& vertices, float softness);

private:
    Shader shader_;
    unsigned int vao_ = 0;
    unsigned int vbo_ = 0;
    float minPixels_ = 0.0f;
};

} // namespace christmas

#endif // CHRISTMAS_PARTICLES_HPP
