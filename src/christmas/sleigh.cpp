#include <christmas/sleigh.hpp>

#include <christmas/config.hpp>
#include <christmas/fairy_lights.hpp>
#include <christmas/models.hpp>

#include <algorithm>
#include <cmath>
#include <string>

namespace christmas {

// The sleigh with Santa aboard, and reindeer in pairs out in front
void Sleigh::setup(const YAML::Node& sleigh, ModelLibrary& models) {
    centre_ = vec2Or(sleigh, "centre", centre_);
    radius_ = valueOr(sleigh, "radius", radius_);
    height_ = valueOr(sleigh, "height", height_);
    degPerSec_ = valueOr(sleigh, "deg_per_sec", degPerSec_);
    startDeg_ = valueOr(sleigh, "start_deg", startDeg_);
    bankDeg_ = valueOr(sleigh, "bank_deg", bankDeg_);
    wave_ = valueOr(sleigh, "wave_height", wave_);
    bobHeight_ = valueOr(sleigh, "bob_height", bobHeight_);
    bobPitchDeg_ = valueOr(sleigh, "bob_pitch_deg", bobPitchDeg_);
    bobPeriod_ = valueOr(sleigh, "bob_period", bobPeriod_);

    const float scale = valueOr(sleigh, "scale", 1.0f);
    if (Model* model = models.get(valueOr(sleigh, "model", std::string("sleigh")))) {
        sleighFlyer_ = static_cast<int>(flyers_.size());
        flyers_.push_back({model, 0.0f, glm::vec3(0.0f), scale, 0.0f, 0.0f});
    }
    if (Model* model = models.get(valueOr(sleigh, "rider", std::string("santa")))) {
        const glm::vec3 seat = vec3Or(sleigh, "rider_offset", glm::vec3(0.0f, 0.5f, 0.0f));
        flyers_.push_back({model, 0.0f, seat, scale * valueOr(sleigh, "rider_scale", 1.0f), 0.0f, 0.0f});
    }
    if (Model* model = models.get(valueOr(sleigh, "team", std::string("reindeer")))) {
        const int pairs = valueOr(sleigh, "pairs", 3);
        const float lead = valueOr(sleigh, "lead", 3.5f);       // sleigh to the first pair
        const float spacing = valueOr(sleigh, "spacing", 3.0f); // between pairs
        const float gap = valueOr(sleigh, "pair_gap", 1.6f);    // between the two in a pair
        for (int pair = 0; pair < pairs; ++pair) {
            for (int side = -1; side <= 1; side += 2) {
                // Stagger the gallop along the team and between left and right
                const float phase = 0.37f * static_cast<float>(pair) + (side > 0 ? 0.5f : 0.0f);
                teamFlyers_[side > 0 ? 1 : 0].push_back(static_cast<int>(flyers_.size()));
                flyers_.push_back({model, lead + spacing * static_cast<float>(pair),
                    glm::vec3(0.5f * gap * static_cast<float>(side), 0.0f, 0.0f), scale, phase, 1.0f});
            }
        }
    }

    if (sleigh["trail"] && sleighFlyer_ >= 0) {
        const YAML::Node& trail = sleigh["trail"];
        trailCount_ = std::max(0, valueOr(trail, "count", 260));
        trailLife_ = std::max(0.1f, valueOr(trail, "life", trailLife_));
        trailFrom_ = vec3Or(trail, "from", trailFrom_ / kCmPerMetre) * kCmPerMetre;
        trailSpread_ = valueOr(trail, "spread", trailSpread_);
        trailFall_ = valueOr(trail, "fall", trailFall_);
        trailSize_ = vec2Or(trail, "size", trailSize_);
        trailColor_ = vec3Or(trail, "color", trailColor_);
        trailBrightness_ = valueOr(trail, "brightness", trailBrightness_);
    }

    if (sleigh["lights"] && sleighFlyer_ >= 0) {
        const YAML::Node& lights = sleigh["lights"];
        lights_ = valueOr(lights, "enabled", true);
        const glm::vec3 warm = vec3Or(lights, "lamp_color", lampColor_);
        lampColor_ = warm;
        selfLight_ = warm * valueOr(lights, "self_light", 0.45f);
        lampBrightness_ = valueOr(lights, "lamp_brightness", lampBrightness_);
        lampSize_ = valueOr(lights, "lamp_size", lampSize_);
        lampBeam_ = valueOr(lights, "lamp_beam", lampBeam_);
        ropeFrom_ = vec3Or(lights, "rope_from", ropeFrom_ / kCmPerMetre) * kCmPerMetre;
        ropeOnReindeer_ = vec3Or(lights, "rope_on_reindeer", ropeOnReindeer_ / kCmPerMetre) * kCmPerMetre;
        ropeWidth_ = valueOr(lights, "rope_width", ropeWidth_);
        ropeSag_ = valueOr(lights, "rope_sag", ropeSag_);
        ropeBulbSpacing_ = std::max(0.05f, valueOr(lights, "rope_bulb_spacing", ropeBulbSpacing_));
        ropeBulbSize_ = valueOr(lights, "rope_bulb_size", ropeBulbSize_);
        ropeColor_ = vec3Or(lights, "rope_color", ropeColor_);

        // Lamps in a row down each side of the sleigh, between two points given for one
        // side and mirrored for the other
        const int perSide = std::max(0, valueOr(lights, "lamps_per_side", 4));
        const glm::vec3 back = vec3Or(lights, "lamp_back", glm::vec3(1.0f, 0.35f, -1.15f)) * kCmPerMetre;
        const glm::vec3 front = vec3Or(lights, "lamp_front", glm::vec3(1.0f, 0.35f, 1.0f)) * kCmPerMetre;
        for (int i = 0; i < perSide; ++i) {
            const float along = perSide > 1 ? static_cast<float>(i) / (perSide - 1) : 0.5f;
            const glm::vec3 point = glm::mix(back, front, along);
            lampPoints_.push_back(point);
            lampPoints_.push_back(glm::vec3(-point.x, point.y, point.z));
        }
        if (!lights_) selfLight_ = glm::vec3(0.0f);
    }
}

// Where a flyer (the sleigh, Santa or a reindeer) is at a given time
glm::mat4 Sleigh::flyerToVillage(const Flyer& flyer, float time) const {
    // Anticlockwise seen from above; flyers further ahead are further round the circle
    const float angle = glm::radians(startDeg_ + degPerSec_ * time)
        + flyer.ahead / radius_;
    const glm::vec3 outward(std::cos(angle), 0.0f, -std::sin(angle));
    const glm::vec3 forward(-std::sin(angle), 0.0f, -std::cos(angle));

    const float bob = std::sin(kTwoPi * (time / bobPeriod_ + flyer.phase));
    const float height = height_
        + wave_ * std::sin(2.0f * angle)
        + flyer.gallop * bobHeight_ * bob;
    const glm::vec3 position = mapToVillage(centre_.x, centre_.y)
        + (outward * radius_ + glm::vec3(0.0f, height, 0.0f)) * kCmPerMetre;

    // Models face +Z with +X on their left. Yaw to face along the path, roll into the
    // turn, then nod with the gallop; the offset rides along in that tilted frame.
    const float yaw = glm::degrees(std::atan2(forward.x, forward.z));
    const float pitch = flyer.gallop * bobPitchDeg_ * std::cos(kTwoPi * (time / bobPeriod_ + flyer.phase));
    return glm::translate(glm::mat4(1.0f), position)
        * rotateY(yaw)
        * glm::rotate(glm::mat4(1.0f), glm::radians(-bankDeg_), glm::vec3(0.0f, 0.0f, 1.0f))
        * glm::translate(glm::mat4(1.0f), glm::vec3(-flyer.offset.x, flyer.offset.y, flyer.offset.z) * kCmPerMetre)
        * glm::rotate(glm::mat4(1.0f), glm::radians(pitch), glm::vec3(1.0f, 0.0f, 0.0f))
        * glm::scale(glm::mat4(1.0f), glm::vec3(flyer.scale));
}

void Sleigh::update(float time, std::vector<DrawItem>& out) {
    flyerTransforms_.clear();
    for (const Flyer& flyer : flyers_) {
        const glm::mat4 toVillage = flyerToVillage(flyer, time);
        flyerTransforms_.push_back(toVillage);
        for (Mesh& mesh : flyer.model->meshes()) {
            out.push_back({&mesh, toVillage, glm::mat4(1.0f), 0.0f, false, selfLight_});
        }
    }
}

void Sleigh::buildLights(const EffectFrame& frame, const LightString& string,
                         ParticleList& lights, ParticleList& ropes) const {
    if (!lights_ || sleighFlyer_ < 0 || flyerTransforms_.size() != flyers_.size()) return;
    const float worldPerMetre = frame.worldPerMetre;
    const glm::vec3& right = frame.right;
    const glm::vec3& up = frame.up;
    const glm::mat4& sleighToVillage = flyerTransforms_[sleighFlyer_];
    auto toWorld = [&frame](const glm::vec3& village) { return frame.toWorld(village); };
    const glm::vec3 villageUp = glm::normalize(glm::vec3(frame.villageToWorld * glm::vec4(0.0f, 1.0f, 0.0f, 0.0f)));

    // --- Lamps: a bright dot each, with a wide faint pool of light hanging beneath ---
    for (const glm::vec3& point : lampPoints_) {
        const glm::vec3 world = toWorld(glm::vec3(sleighToVillage * glm::vec4(point, 1.0f)));
        if (lampBeam_ > 0.0f) {
            for (int step = 1; step <= 3; ++step) {
                const float drop = 0.45f * static_cast<float>(step);
                addParticle(lights, world - villageUp * (drop * worldPerMetre),
                    (0.7f + 0.5f * static_cast<float>(step)) * worldPerMetre,
                    glm::vec4(lampColor_, lampBeam_ / static_cast<float>(step)), right, up);
            }
        }
        addParticle(lights, world, lampSize_ * worldPerMetre,
            glm::vec4(lampColor_ * lampBrightness_, 1.0f), right, up);
    }

    // --- Ropes: sleigh -> first reindeer -> next reindeer..., one line down each side ---
    const float ropeTime = frame.time + 4.0f;     // out of step with the trees
    for (int side = 0; side < 2; ++side) {
        // Flyers have +X on their left; side 0 is the line built with a negative offset
        const float mirror = side == 0 ? 1.0f : -1.0f;
        std::vector<glm::vec3> anchors;     // village space
        anchors.push_back(glm::vec3(sleighToVillage * glm::vec4(ropeFrom_.x * mirror, ropeFrom_.y, ropeFrom_.z, 1.0f)));
        for (int index : teamFlyers_[side]) {
            anchors.push_back(glm::vec3(flyerTransforms_[index] * glm::vec4(ropeOnReindeer_, 1.0f)));
        }

        int bulb = 0;
        float sinceBulb = ropeBulbSpacing_ * 0.5f;
        for (size_t span = 0; span + 1 < anchors.size(); ++span) {
            // Each span hangs in a shallow curve between its two ends
            const int kPieces = 8;
            glm::vec3 previous = toWorld(anchors[span]);
            for (int piece = 1; piece <= kPieces; ++piece) {
                const float along = static_cast<float>(piece) / kPieces;
                const float dip = ropeSag_ * kCmPerMetre * 4.0f * along * (1.0f - along);
                const glm::vec3 point = toWorld(glm::mix(anchors[span], anchors[span + 1], along) - glm::vec3(0.0f, dip, 0.0f));

                // A thin strip turned to face the camera
                const glm::vec3 direction = point - previous;
                const float length = glm::length(direction);
                if (length > 1e-6f) {
                    glm::vec3 across = glm::cross(direction, frame.cameraPos - previous);
                    const float acrossLength = glm::length(across);
                    if (acrossLength > 1e-9f) {
                        across *= 0.5f * ropeWidth_ * worldPerMetre / acrossLength;
                        const glm::vec4 color(ropeColor_, 1.0f);
                        const ParticleVertex corners[4] = {
                            {previous - across, {0.0f, 0.0f}, color}, {point - across, {0.0f, 0.0f}, color},
                            {point + across, {0.0f, 0.0f}, color}, {previous + across, {0.0f, 0.0f}, color},
                        };
                        for (int index : {0, 1, 2, 0, 2, 3}) ropes.push_back(corners[index]);
                    }

                    // Bulbs at even distances along the rope
                    float walked = 0.0f;
                    const float lengthMetres = length / worldPerMetre;
                    while (sinceBulb + (lengthMetres - walked) >= ropeBulbSpacing_) {
                        walked += ropeBulbSpacing_ - sinceBulb;
                        sinceBulb = 0.0f;
                        const float level = string.level(bulb, ropeTime);
                        if (level >= 0.02f) {
                            addParticle(lights, previous + direction * (walked / lengthMetres),
                                ropeBulbSize_ * worldPerMetre,
                                glm::vec4(string.color(bulb), level), right, up);
                        }
                        ++bulb;
                    }
                    sinceBulb += lengthMetres - walked;
                }
                previous = point;
            }
        }
    }
}

// Sparkle k was shed `age` seconds ago from wherever the back of the sleigh was then;
// since then it has drifted down, shrunk and faded, flickering as it goes.
void Sleigh::buildTrail(const EffectFrame& frame, ParticleList& out) const {
    if (trailCount_ <= 0 || sleighFlyer_ < 0) return;
    const float worldPerMetre = frame.worldPerMetre;
    const float time = frame.time;
    const Flyer& sleigh = flyers_[sleighFlyer_];
    for (int k = 0; k < trailCount_; ++k) {
        const float shifted = time + trailLife_ * static_cast<float>(k) / static_cast<float>(trailCount_);
        const float age = std::fmod(shifted, trailLife_);
        const float born = time - age;
        if (born < 0.0f) continue;
        const float life = age / trailLife_;

        // Each sparkle gets its own repeatable scatter, different every time round
        const unsigned int round = static_cast<unsigned int>(shifted / trailLife_);
        const unsigned int id = static_cast<unsigned int>(k);
        const glm::vec3 scatter(hash01(id, round * 3u) - 0.5f, hash01(id, round * 3u + 1u) - 0.5f,
                                hash01(id, round * 3u + 2u) - 0.5f);
        const float sparkle = hash01(id, round + 977u);

        const glm::vec3 shed = glm::vec3(flyerToVillage(sleigh, born) * glm::vec4(trailFrom_, 1.0f));
        const glm::vec3 village = shed
            + (scatter * (trailSpread_ * (0.4f + 1.2f * life))
               - glm::vec3(0.0f, trailFall_ * age, 0.0f)) * kCmPerMetre;

        // Glitter: quick flickers at a rate of its own, on top of a steady fade
        const float flicker = 0.35f + 0.65f * std::pow(0.5f + 0.5f * std::sin(time * (14.0f + 18.0f * sparkle) + 40.0f * sparkle), 3.0f);
        const float alpha = (1.0f - life) * (1.0f - life) * flicker;
        if (alpha < 0.02f) continue;
        // Mostly gold, some nearly white
        const glm::vec3 color = glm::mix(trailColor_, glm::vec3(1.0f, 0.97f, 0.85f), sparkle * sparkle) * trailBrightness_;
        const float size = glm::mix(trailSize_.x, trailSize_.y, life) * (0.6f + 0.8f * sparkle) * worldPerMetre;
        addParticle(out, frame.toWorld(village), size,
            glm::vec4(color, alpha), frame.right, frame.up);
    }
}

} // namespace christmas
