#ifndef CHRISTMAS_FAIRY_LIGHTS_HPP
#define CHRISTMAS_FAIRY_LIGHTS_HPP

#include <christmas/common.hpp>
#include <christmas/particles.hpp>

#include <map>
#include <vector>

namespace YAML { class Node; }

namespace christmas {

class ModelLibrary;

enum class LightPattern { Steady, Alternate, Chase, Fade, Twinkle, Colours };

// How bright one bulb is (0 to 1) under a pattern at a moment in time
float bulbLevel(LightPattern pattern, int bulb, int colorCount, float time);

// How every string of fairy lights in the village behaves: the colours along it and the
// cycle of blink patterns it steps through, like a shop-bought set. The pines, the big
// tree, the train and the sleigh's ropes all share one of these.
class LightString {
public:
    // Reads `colors`, `patterns`, `pattern_seconds` and `brightness` from `tree_lights:`
    void configure(const YAML::Node& lights);

    LightPattern patternAt(float time) const;
    int colorCount() const { return static_cast<int>(colors_.size()); }
    // Brightness of bulb number `bulb` at `time`, under the pattern showing then
    float level(int bulb, float time) const { return bulbLevel(patternAt(time), bulb, colorCount(), time); }
    // Colour of bulb number `bulb` when fully on
    glm::vec3 color(int bulb) const { return colors_[bulb % colorCount()] * brightness_; }

private:
    std::vector<glm::vec3> colors_{{1.0f, 0.20f, 0.15f}, {1.0f, 0.75f, 0.20f}, {0.20f, 0.90f, 0.35f}, {0.25f, 0.55f, 1.0f}};
    std::vector<LightPattern> patterns_;    // empty: steady
    float patternSeconds_ = 6.0f;
    float brightness_ = 1.4f;
};

// A string of bulbs wound round each pine tree, drawn as dots
class PineLights {
public:
    // Winds a string round every tree in `instances` whose model is listed under `models`
    void setup(const YAML::Node& lights, ModelLibrary& models, const std::vector<Instance>& instances);

    bool empty() const { return trees_.empty(); }
    // Adds this moment's lit bulbs to `out`
    void build(const EffectFrame& frame, const LightString& string, ParticleList& out) const;

private:
    struct Tree {
        const std::vector<glm::vec3>* bulbs;    // model space, cm, just outside the tree's surface
        glm::mat4 transform;                    // model space -> village space
        float timeOffset;                       // so the trees aren't all in step
    };
    std::map<Model*, std::vector<glm::vec3>> bulbsByModel_;
    std::vector<Tree> trees_;
    float size_ = 0.2f;     // metres across each bulb
};

} // namespace christmas

#endif // CHRISTMAS_FAIRY_LIGHTS_HPP
