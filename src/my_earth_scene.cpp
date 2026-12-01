#include <my_earth_scene.hpp>

#define _USE_MATH_DEFINES
#include <math.h>

#include <glm/gtc/matrix_transform.hpp>

EarthScene::EarthScene(const CLIOptions& options)
    : options_(options),
      shader_(options.earthVertexShaderPath.c_str(), options.earthFragmentShaderPath.c_str()),
      earthModel_(options.earthModelPath, "Earth"),
      moonModel_(options.moonModelPath, "Moon"),
      spitfireModel_(options.spitfireModelPath, "Spitfire") {}

void EarthScene::render(const FrameContext& frame) {
    const glm::vec3& earthPos = frame.anchorPos;
    const float elapsedTime = frame.elapsedTime;

    // Rotate the model slowly about the y-axis
    yRot_ += 20.0f * frame.deltaTime;
    yRot_ = fmodf(yRot_, 360.0f);

    // Slightly scale down to keep fully within the frame
    glm::mat4 model = glm::identity<glm::mat4>();
    model = glm::scale(model, glm::vec3(options_.earthScale));
    model = glm::rotate(model, glm::radians(yRot_), glm::vec3(0.0f, 1.0f, 0.0f));
    model = glm::translate(glm::mat4(1.0f), earthPos) * model;

    // Set shader uniforms
    shader_.use();
    shader_.setMat4("model", model);
    shader_.setMat4("view", frame.view);
    shader_.setMat4("projection", frame.projection);

    // Lighting uniforms for current shader (world space)
    shader_.setVec3("lightPos", glm::vec3(5.0f, 0.0f, 5.0f));
    shader_.setVec3("viewPos", frame.viewPos);
    shader_.setFloat("shininess", 32.0f);
    earthModel_.draw(shader_);

    // Earth transform without scale: translation to earthPos and Earth rotation
    glm::mat4 earthTR = glm::translate(glm::mat4(1.0f), earthPos) *
                        glm::rotate(glm::mat4(1.0f), glm::radians(yRot_), glm::vec3(0.0f, 1.0f, 0.0f));

    // Spin propeller meshes via a per-mesh transform
    float propAngle = (2.0f * M_PI) * options_.propellerRps * elapsedTime; // radians
    auto propellerTransform = [&](const std::string& meshName) -> glm::mat4 {
        std::string lower = meshName;
        for (char& c : lower) c = static_cast<char>(::tolower(c));
        if (lower.find("prop") != std::string::npos) {
            return glm::rotate(glm::mat4(1.0f), propAngle, options_.propellerAxis);
        }
        return glm::mat4(1.0f);
    };

    // Four Spitfires spaced 90 degrees apart, orbiting in Earth's local XZ plane (equator)
    float theta = glm::radians(elapsedTime * options_.spitfireOrbitSpeedDeg);
    for (int i = 0; i < 4; ++i) {
        float adjustedTheta = theta + glm::radians(90.0f * i);

        glm::vec3 orbitPos = glm::vec3(
            options_.spitfireOrbitRadius * cosf(adjustedTheta),
            0.0f,
            options_.spitfireOrbitRadius * sinf(adjustedTheta)
        );

        // Tangent direction along the orbit (forward direction) in Earth-local frame
        glm::vec3 forward = glm::normalize(glm::vec3(-sinf(adjustedTheta), 0.0f, cosf(adjustedTheta)));
        glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f)));
        // Recompute up to ensure orthonormal basis
        glm::vec3 up = glm::normalize(glm::cross(right, forward));

        // Columns are the basis vectors (Earth-local): right, up, forward
        glm::mat4 basis(1.0f);
        basis[0] = glm::vec4(right, 0.0f);
        basis[1] = glm::vec4(up, 0.0f);
        basis[2] = glm::vec4(forward, 0.0f);

        // Compose spitfire relative to Earth: Earth TR -> orbit translate -> orientation -> local roll -> scale
        glm::mat4 planeModel = earthTR
            * glm::translate(glm::mat4(1.0f), orbitPos)
            * basis
            * glm::rotate(glm::mat4(1.0f), glm::radians(-45.0f), glm::vec3(0.0f, 0.0f, 1.0f))
            * glm::scale(glm::mat4(1.0f), glm::vec3(options_.spitfireScale));
        shader_.setMat4("model", planeModel);
        spitfireModel_.drawWithTransforms(shader_, propellerTransform);
    }

    // Moon orbit parameters
    float moonTheta = glm::radians(elapsedTime * options_.moonOrbitSpeedDeg);
    glm::vec3 moonOrbitPos = glm::vec3(
        options_.moonOrbitRadius * cosf(moonTheta),
        0.0f,
        options_.moonOrbitRadius * sinf(moonTheta)
    );

    // Compute moon orientation to always face Earth
    glm::vec3 moonForward = glm::normalize(-moonOrbitPos); // Point towards Earth
    glm::vec3 moonRight = glm::normalize(glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), moonForward));
    glm::vec3 moonUp = glm::normalize(glm::cross(moonForward, moonRight));

    glm::mat4 moonBasis(1.0f);
    moonBasis[0] = glm::vec4(moonRight, 0.0f);
    moonBasis[1] = glm::vec4(moonUp, 0.0f);
    moonBasis[2] = glm::vec4(moonForward, 0.0f);

    glm::mat4 moonModelMatrix = earthTR
        * glm::translate(glm::mat4(1.0f), moonOrbitPos)
        * moonBasis
        * glm::scale(glm::mat4(1.0f), glm::vec3(options_.moonScale));

    shader_.setMat4("model", moonModelMatrix);
    moonModel_.draw(shader_);
}
