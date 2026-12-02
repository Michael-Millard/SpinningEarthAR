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

} // namespace christmas

#endif // CHRISTMAS_FAIRY_LIGHTS_HPP
