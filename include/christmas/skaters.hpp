#ifndef CHRISTMAS_SKATERS_HPP
#define CHRISTMAS_SKATERS_HPP

#include <christmas/common.hpp>

#include <vector>

namespace YAML { class Node; }

namespace christmas {

class ModelLibrary;

// Skaters circling a loop on the rink: out along one arc, round a half-circle turn, back
// along a smaller arc, and round again. All in map metres round the rink's centre.
class Skaters {
public:
    void setup(const YAML::Node& skaters, ModelLibrary& models);

    // Adds this moment's skaters to `out`
    void update(float time, std::vector<DrawItem>& out) const;

private:
    struct Skater {
        Model* model;
        float speed;        // metres per second along the loop
        float lane;         // metres outside (+) or inside (-) the loop's centre line
        float start;        // 0..1 of the way round the loop at time 0
        float scale;
        float phase;        // offsets the side-to-side sway
    };
    // Where a skater is at a given time
    glm::mat4 skaterToVillage(const Skater& skater, float time) const;

    std::vector<Skater> skaters_;
    glm::vec2 centre_{0.0f};
    float inner_ = 11.0f;
    float outer_ = 15.0f;
    float startDeg_ = 252.0f;
    float endDeg_ = 326.0f;
    float height_ = 0.06f;      // top of the ice
    float swayDeg_ = 7.0f;
    float stride_ = 1.4f;       // seconds per left-right sway
};

} // namespace christmas

#endif // CHRISTMAS_SKATERS_HPP
