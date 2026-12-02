#ifndef CHRISTMAS_SLEIGH_HPP
#define CHRISTMAS_SLEIGH_HPP

#include <christmas/common.hpp>
#include <christmas/particles.hpp>

#include <vector>

namespace YAML { class Node; }

namespace christmas {

class LightString;
class ModelLibrary;

// The sleigh, Santa and the reindeer, flying a banked circle above the village. Each one
// is placed on the circle by how far ahead of the sleigh it is.
class Sleigh {
public:
    void setup(const YAML::Node& sleigh, ModelLibrary& models);

    // Adds this moment's sleigh and team to `out`. Call before the build functions.
    void update(float time, std::vector<DrawItem>& out);

    // Lamps down both sides of the sleigh, and ropes strung with fairy lights running from
    // the sleigh along each line of reindeer. The lamps and bulbs go into `lights` (so they
    // get a halo); the ropes themselves go into `ropes` as thin camera-facing strips.
    bool hasLights() const { return lights_; }
    void buildLights(const EffectFrame& frame, const LightString& string,
                     ParticleList& lights, ParticleList& ropes) const;

    // Golden sparkles shed behind the sleigh, drifting down and twinkling out
    bool hasTrail() const { return trailCount_ > 0; }
    void buildTrail(const EffectFrame& frame, ParticleList& out) const;

private:
    struct Flyer {
        Model* model;
        float ahead;            // metres along the flight path in front of the sleigh
        glm::vec3 offset;       // metres: x to the flyer's right, y up, z forward
        float scale;
        float phase;            // offsets the bobbing so the team doesn't move as one
        float gallop;           // how much of the bob and pitch this flyer gets (0 = rides rigidly)
    };
    // Where a flyer is at a given time
    glm::mat4 flyerToVillage(const Flyer& flyer, float time) const;

    std::vector<Flyer> flyers_;
    std::vector<glm::mat4> flyerTransforms_;    // this frame's flyers_, model space -> village space
    int sleighFlyer_ = -1;                      // index of the sleigh in flyers_
    std::vector<int> teamFlyers_[2];            // reindeer down the left and right lines, nearest first

    // Flight path
    glm::vec2 centre_{0.0f};
    float radius_ = 16.0f;
    float height_ = 17.0f;
    float degPerSec_ = 18.0f;
    float startDeg_ = 0.0f;
    float bankDeg_ = 12.0f;
    float wave_ = 1.0f;         // metres the whole path rises and falls round the loop
    float bobHeight_ = 0.35f;
    float bobPitchDeg_ = 7.0f;
    float bobPeriod_ = 0.9f;

    // Lights
    bool lights_ = false;
    glm::vec3 selfLight_{0.0f};                 // warm light on the sleigh, Santa and the reindeer
    glm::vec3 lampColor_{1.0f, 0.80f, 0.45f};
    float lampBrightness_ = 1.5f;
    float lampSize_ = 0.3f;                     // metres
    float lampBeam_ = 0.2f;                     // strength of the soft pool of light under each lamp
    std::vector<glm::vec3> lampPoints_;         // sleigh model space, cm
    glm::vec3 ropeFrom_{45.0f, 75.0f, 150.0f};  // on the sleigh, cm; x is mirrored for the other side
    glm::vec3 ropeOnReindeer_{0.0f, 105.0f, 0.0f};
    float ropeWidth_ = 0.05f;                   // metres
    float ropeSag_ = 0.25f;                     // metres each span dips in the middle
    float ropeBulbSpacing_ = 0.45f;             // metres
    float ropeBulbSize_ = 0.2f;
    glm::vec3 ropeColor_{0.45f, 0.30f, 0.16f};

    // Trail
    int trailCount_ = 0;
    float trailLife_ = 2.8f;                    // seconds
    glm::vec3 trailFrom_{0.0f, 70.0f, -160.0f}; // back of the sleigh, model space, cm
    float trailSpread_ = 0.6f;                  // metres
    float trailFall_ = 0.6f;                    // metres per second
    glm::vec2 trailSize_{0.32f, 0.06f};         // metres across, new and old
    glm::vec3 trailColor_{1.0f, 0.80f, 0.30f};
    float trailBrightness_ = 1.6f;
};

} // namespace christmas

#endif // CHRISTMAS_SLEIGH_HPP
