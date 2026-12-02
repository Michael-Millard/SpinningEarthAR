#ifndef CHRISTMAS_COMMON_HPP
#define CHRISTMAS_COMMON_HPP

#include <my_model.hpp>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

// Things every part of the Christmas village shares.
//
// "Village space" is in centimetres, Y-up, matching the model files. Config files use map
// coordinates in metres instead: [x, y] with x to the east and y to the north, which lands
// at village-space (x, 0, -y).
namespace christmas {

constexpr float kCmPerMetre = 100.0f;
constexpr float kPi = 3.14159265359f;
constexpr float kTwoPi = 6.28318530718f;
inline const glm::vec3 kUp(0.0f, 1.0f, 0.0f);

// Map coordinates (metres, x east / y north) plus a height -> village space (cm, Y-up)
inline glm::vec3 mapToVillage(float x, float y, float height = 0.0f) {
    return glm::vec3(x, height, -y) * kCmPerMetre;
}

inline glm::mat4 rotateY(float degrees) {
    return glm::rotate(glm::mat4(1.0f), glm::radians(degrees), kUp);
}

// A repeatable random number from 0 to 1 for a pair of whole numbers
float hash01(unsigned int a, unsigned int b);

// The furthest point at which a ray hits a mesh, as a distance along the ray (-1 if it misses)
float furthestHit(const Mesh& mesh, const glm::vec3& origin, const glm::vec3& dir);

// A model standing still in the village
struct Instance {
    Model* model;
    glm::mat4 transform;    // model space -> village space
};

// One mesh of something that moves or changes: placed afresh every frame
struct DrawItem {
    Mesh* mesh;
    glm::mat4 model;        // model space -> village space
    glm::mat4 meshModel;    // extra per-mesh transform in model space (spinning wheels)
    float emissive = 0.0f;  // above 0: drawn unlit at this brightness whatever the mesh is called (the moon)
    bool alsoLit = false;   // with emissive: keep the ordinary lighting and add the glow on top
    glm::vec3 selfLight{0.0f};  // extra light added to the ordinary lighting (the lamp-lit sleigh)
};

// What the see-through effects need to know about the frame being drawn
struct EffectFrame {
    glm::mat4 view{1.0f};
    glm::mat4 projection{1.0f};
    glm::mat4 villageToWorld{1.0f};
    glm::vec3 right{1.0f, 0.0f, 0.0f};  // the camera's right and up in world space: dots are
    glm::vec3 up{0.0f, 1.0f, 0.0f};     // built from these so that they face the camera
    glm::vec3 cameraPos{0.0f};
    float worldPerMetre = 1.0f;         // world units per metre of village
    float time = 0.0f;

    EffectFrame(const glm::mat4& view, const glm::mat4& projection, const glm::mat4& villageToWorld, float time);

    glm::vec3 toWorld(const glm::vec3& village) const {
        return glm::vec3(villageToWorld * glm::vec4(village, 1.0f));
    }
};

} // namespace christmas

#endif // CHRISTMAS_COMMON_HPP
