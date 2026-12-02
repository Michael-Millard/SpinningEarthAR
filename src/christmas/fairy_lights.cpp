#include <christmas/fairy_lights.hpp>

#include <christmas/config.hpp>
#include <christmas/models.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>
#include <string>

namespace christmas {

float bulbLevel(LightPattern pattern, int bulb, int colorCount, float time) {
    switch (pattern) {
    case LightPattern::Steady:
        return 1.0f;
    case LightPattern::Alternate:
        // Odd and even bulbs swap about every two-thirds of a second
        return ((bulb + static_cast<int>(time * 1.5f)) % 2 == 0) ? 1.0f : 0.0f;
    case LightPattern::Chase: {
        // A lit stretch runs up the string, repeating every 8 bulbs
        const float wave = std::cos(kTwoPi * (static_cast<float>(bulb) / 8.0f - time * 0.9f));
        return std::pow(std::max(0.0f, wave), 3.0f);
    }
    case LightPattern::Fade:
        // The whole string breathes in and out together
        return 0.5f - 0.5f * std::cos(time * 2.2f);
    case LightPattern::Twinkle: {
        // Each bulb flickers at random, re-rolled five times a second
        unsigned int n = static_cast<unsigned int>(bulb) * 374761393u
            + static_cast<unsigned int>(time * 5.0f) * 668265263u;
        n = (n ^ (n >> 13)) * 1274126177u;
        return ((n ^ (n >> 16)) & 0xff) > 90 ? 1.0f : 0.08f;
    }
    case LightPattern::Colours:
        // One colour at a time takes its turn
        return (bulb % colorCount == static_cast<int>(time * 1.2f) % colorCount) ? 1.0f : 0.04f;
    }
    return 1.0f;
}

void LightString::configure(const YAML::Node& lights) {
    brightness_ = valueOr(lights, "brightness", brightness_);
    patternSeconds_ = std::max(0.5f, valueOr(lights, "pattern_seconds", patternSeconds_));

    if (lights["colors"]) {
        std::vector<glm::vec3> colors;
        for (const auto& item : lights["colors"]) {
            const auto rgb = item.as<std::vector<float>>();
            if (rgb.size() == 3) colors.push_back(glm::vec3(rgb[0], rgb[1], rgb[2]));
        }
        if (!colors.empty()) colors_ = colors;
    }

    static const std::map<std::string, LightPattern> kPatterns = {
        {"steady", LightPattern::Steady}, {"alternate", LightPattern::Alternate},
        {"chase", LightPattern::Chase}, {"fade", LightPattern::Fade},
        {"twinkle", LightPattern::Twinkle}, {"colours", LightPattern::Colours},
        {"colors", LightPattern::Colours},
    };
    if (lights["patterns"]) {
        for (const auto& item : lights["patterns"]) {
            auto found = kPatterns.find(item.as<std::string>());
            if (found != kPatterns.end()) {
                patterns_.push_back(found->second);
            } else {
                std::cout << "Christmas scene: unknown light pattern '" << item.as<std::string>() << "'" << std::endl;
            }
        }
    }
}

LightPattern LightString::patternAt(float time) const {
    if (patterns_.empty()) return LightPattern::Steady;
    return patterns_[static_cast<size_t>(time / patternSeconds_) % patterns_.size()];
}

} // namespace christmas
