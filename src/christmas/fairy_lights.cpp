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

// Winds a string of bulbs round every placed tree of the listed models
void PineLights::setup(const YAML::Node& lights, ModelLibrary& models, const std::vector<Instance>& instances) {
    const float spacing = std::max(1.0f, valueOr(lights, "spacing", 0.45f) * kCmPerMetre);
    const float turnsPerMetre = valueOr(lights, "turns_per_metre", 0.9f);
    const float from = valueOr(lights, "from", 0.22f);
    const float to = valueOr(lights, "to", 0.93f);
    const float standOff = valueOr(lights, "stand_off", 0.04f) * kCmPerMetre;
    size_ = valueOr(lights, "size", size_);

    // How far the tree's surface is from its trunk line, looking out sideways from a
    // point on that line: the furthest triangle a horizontal ray hits
    auto surfaceDistance = [](Model* model, float height, float angle) {
        const glm::vec3 origin(0.0f, height, 0.0f);
        const glm::vec3 dir(std::cos(angle), 0.0f, std::sin(angle));
        float furthest = -1.0f;
        for (const Mesh& mesh : model->meshes()) {
            furthest = std::max(furthest, furthestHit(mesh, origin, dir));
        }
        return furthest;
    };

    if (lights["models"]) {
        for (const auto& item : lights["models"]) {
            Model* model = models.get(item.as<std::string>());
            if (!model || bulbsByModel_.count(model)) continue;

            // Walk a spiral up the tree in small steps, dropping a bulb every `spacing`
            // along the way
            const float bottom = model->boundsMin().y;
            const float height = model->boundsMax().y - bottom;
            const float turns = turnsPerMetre * (to - from) * height / kCmPerMetre;
            const int kSteps = 800;
            std::vector<glm::vec3>& bulbs = bulbsByModel_[model];
            glm::vec3 previous(0.0f);
            bool havePrevious = false;
            float sinceBulb = spacing;      // so the string starts with a bulb
            for (int step = 0; step <= kSteps; ++step) {
                const float along = static_cast<float>(step) / kSteps;
                const float y = bottom + height * glm::mix(from, to, along);
                const float angle = kTwoPi * turns * along;
                const float distance = surfaceDistance(model, y, angle);
                if (distance < 0.0f) continue;      // nothing there at this height
                const glm::vec3 point(std::cos(angle) * (distance + standOff), y, std::sin(angle) * (distance + standOff));
                if (havePrevious) sinceBulb += glm::length(point - previous);
                previous = point;
                havePrevious = true;
                if (sinceBulb >= spacing) {
                    bulbs.push_back(point);
                    sinceBulb = 0.0f;
                }
            }
        }
    }

    for (const Instance& instance : instances) {
        auto found = bulbsByModel_.find(instance.model);
        if (found == bulbsByModel_.end() || found->second.empty()) continue;
        // Start each tree somewhere different in the cycle of patterns
        const float offset = static_cast<float>(trees_.size()) * 2.7f;
        trees_.push_back({&found->second, instance.transform, offset});
    }
    size_t bulbCount = 0;
    for (const Tree& tree : trees_) bulbCount += tree.bulbs->size();
    std::cout << "Christmas scene: " << bulbCount << " lights on " << trees_.size() << " trees." << std::endl;
}

void PineLights::build(const EffectFrame& frame, const LightString& string, ParticleList& out) const {
    const float worldSize = size_ * glm::length(glm::vec3(frame.villageToWorld[0])) * kCmPerMetre;

    for (const Tree& tree : trees_) {
        const float treeTime = frame.time + tree.timeOffset;
        const glm::mat4 toWorld = frame.villageToWorld * tree.transform;
        for (size_t i = 0; i < tree.bulbs->size(); ++i) {
            const int bulb = static_cast<int>(i);
            const float level = string.level(bulb, treeTime);
            if (level < 0.02f) continue;    // off
            const glm::vec3 world = glm::vec3(toWorld * glm::vec4((*tree.bulbs)[i], 1.0f));
            addParticle(out, world, worldSize,
                glm::vec4(string.color(bulb), level), frame.right, frame.up);
        }
    }
}

} // namespace christmas
