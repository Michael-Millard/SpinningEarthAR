#ifndef CHRISTMAS_TRAIN_HPP
#define CHRISTMAS_TRAIN_HPP

#include <christmas/common.hpp>
#include <christmas/particles.hpp>

#include <vector>

namespace YAML { class Node; }

namespace christmas {

class LightString;
class ModelLibrary;
class Track;

// The train that runs round the track.
//
// Its model is several objects. Each car (and each coupler) is steered on its own from
// two points along its length, so the train bends round the curves. Where everything is
// depends only on the time, so nothing is stored from frame to frame.
class Train {
public:
    // Splits the model into cars by object name and finds each car's wheels. `track` must
    // outlive the train.
    void setup(const YAML::Node& train, const Track& track, ModelLibrary& models);

    // Adds this moment's cars and rolling wheels to `out`
    void update(float time, std::vector<DrawItem>& out) const;

    // Fairy lights along the sides of each car, and the engine's headlamp
    bool hasLights() const { return lights_; }
    void buildLights(const EffectFrame& frame, const LightString& string, ParticleList& out) const;

    // Puffs left behind by the engine's chimney, rising and thinning; furthest first
    bool hasSmoke() const { return smoke_; }
    void buildSmoke(const EffectFrame& frame, ParticleList& out) const;

private:
    struct Wheel {
        Mesh* mesh;
        glm::vec3 centre;       // axle, in model space
        float radius;
    };
    struct Car {
        std::vector<Mesh*> body;
        std::vector<Wheel> wheels;
        float frontX = 0.0f;    // the two points that are held on the track (model X, cm)
        float rearX = 0.0f;
        glm::vec3 boundsMin{0.0f};
        glm::vec3 boundsMax{0.0f};
        std::vector<glm::vec3> bulbs;   // fairy lights along both sides (model space, cm)
    };

    void setupLights(const YAML::Node& lights);
    // Where a car is at a given time: held on the track by two points along its length
    glm::mat4 carToVillage(const Car& car, float time) const;

    const Track* track_ = nullptr;
    std::vector<Car> cars_;
    float speed_ = 0.0f;        // kit cm per second along the loop
    float start_ = 0.0f;        // kit cm along the loop at time 0
    float direction_ = 1.0f;    // -1 runs the loop the other way
    float railTop_ = 9.0f;

    // Lights
    bool lights_ = false;
    glm::vec3 selfLight_{0.0f};             // warm light on the train itself
    float bulbSize_ = 0.18f;                // metres
    bool haveHeadlamp_ = false;
    glm::vec3 headlamp_{0.0f};              // engine model space, cm
    glm::vec3 headlampColor_{1.0f, 0.85f, 0.55f};
    float headlampBrightness_ = 1.6f;
    float headlampSize_ = 0.45f;            // metres
    float headlampBeam_ = 0.25f;            // strength of the glow thrown ahead of the engine

    // Smoke
    bool smoke_ = false;
    glm::vec3 chimney_{0.0f};               // on the first car, model space, cm
    int smokePuffs_ = 36;
    float smokeLife_ = 3.0f;                // seconds
    float smokeRise_ = 1.6f;                // metres per second
    glm::vec2 smokeSize_{0.5f, 2.4f};       // metres across, new and old
    float smokeOpacity_ = 0.45f;
    glm::vec3 smokeColor_{0.78f, 0.80f, 0.86f};
};

} // namespace christmas

#endif // CHRISTMAS_TRAIN_HPP
