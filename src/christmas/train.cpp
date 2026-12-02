#include <christmas/train.hpp>

#include <christmas/config.hpp>
#include <christmas/fairy_lights.hpp>
#include <christmas/models.hpp>
#include <christmas/track.hpp>

#include <algorithm>
#include <cmath>
#include <string>

namespace christmas {

void Train::setup(const YAML::Node& train, const Track& track, ModelLibrary& models) {
    Model* model = models.getByPath(train["path"].as<std::string>(), "Train");
    if (!model || track.empty()) return;
    track_ = &track;

    std::vector<std::string> carNames;
    if (train["cars"]) carNames = train["cars"].as<std::vector<std::string>>();
    const std::string wheelName = valueOr(train, "wheel_name", std::string("Wheel"));

    struct Bounds { glm::vec3 min{1e30f}; glm::vec3 max{-1e30f}; };
    auto boundsOf = [](const Mesh& mesh) {
        Bounds b;
        for (const Vertex& v : mesh.vertices_) {
            b.min = glm::min(b.min, v.position);
            b.max = glm::max(b.max, v.position);
        }
        return b;
    };

    // One car per name, plus a last one for anything that matches none of them
    cars_.assign(carNames.size() + 1, Car{});
    std::vector<Bounds> carBounds(cars_.size());
    for (Mesh& mesh : model->meshes()) {
        const std::string& name = mesh.nodeName_.empty() ? mesh.meshName_ : mesh.nodeName_;
        size_t car = carNames.size();
        for (size_t i = 0; i < carNames.size(); ++i) {
            if (name.find(carNames[i]) != std::string::npos) { car = i; break; }
        }
        const Bounds b = boundsOf(mesh);
        carBounds[car].min = glm::min(carBounds[car].min, b.min);
        carBounds[car].max = glm::max(carBounds[car].max, b.max);
        if (name.find(wheelName) != std::string::npos) {
            // Wheels turn about the axle through the middle of their bounding box
            cars_[car].wheels.push_back({&mesh, (b.min + b.max) * 0.5f, (b.max.y - b.min.y) * 0.5f});
        } else {
            cars_[car].body.push_back(&mesh);
        }
    }
    for (size_t i = 0; i < cars_.size(); ++i) {
        Car& car = cars_[i];
        // Hold a car on the track by its first and last axles; a part without wheels
        // (a coupler) by its two ends
        car.frontX = carBounds[i].min.x;
        car.rearX = carBounds[i].max.x;
        car.boundsMin = carBounds[i].min;
        car.boundsMax = carBounds[i].max;
        if (!car.wheels.empty()) {
            car.frontX = 1e30f;
            car.rearX = -1e30f;
            for (const Wheel& wheel : car.wheels) {
                car.frontX = std::min(car.frontX, wheel.centre.x);
                car.rearX = std::max(car.rearX, wheel.centre.x);
            }
        }
    }
    cars_.erase(std::remove_if(cars_.begin(), cars_.end(),
        [](const Car& car) { return car.body.empty() && car.wheels.empty(); }), cars_.end());

    // Speeds and distances are kept in the kit's own cm; the whole loop is scaled up afterwards
    speed_ = valueOr(train, "speed", 0.0f) * kCmPerMetre / track.scale();
    direction_ = valueOr(train, "reverse", false) ? -1.0f : 1.0f;
    railTop_ = valueOr(train, "rail_top_cm", railTop_);
    const size_t startPiece = std::min(track.pieceCount() - 1, static_cast<size_t>(valueOr(train, "on_piece", 0)));
    start_ = track.pieceMiddle(startPiece);

    if (train["lights"]) setupLights(train["lights"]);

    // Smoke comes out of a point on the first car (the engine, if `cars` lists it first)
    if (train["smoke"] && !cars_.empty()) {
        const YAML::Node& smoke = train["smoke"];
        smoke_ = valueOr(smoke, "enabled", true);
        chimney_ = vec3Or(smoke, "chimney_cm", chimney_);
        smokePuffs_ = std::max(1, valueOr(smoke, "puffs", smokePuffs_));
        smokeLife_ = std::max(0.1f, valueOr(smoke, "life", smokeLife_));
        smokeRise_ = valueOr(smoke, "rise", smokeRise_);
        smokeSize_ = vec2Or(smoke, "size", smokeSize_);
        smokeOpacity_ = valueOr(smoke, "opacity", smokeOpacity_);
        smokeColor_ = vec3Or(smoke, "color", smokeColor_);
    }
}

// Strings bulbs along both sides of every car that has wheels, and finds the front of
// the engine for its headlamp
void Train::setupLights(const YAML::Node& lights) {
    lights_ = valueOr(lights, "enabled", true);
    if (!lights_ || cars_.empty()) return;

    const float metre = kCmPerMetre / track_->scale();      // one village metre in the model's cm
    selfLight_ = vec3Or(lights, "self_light_color", glm::vec3(1.0f, 0.85f, 0.6f)) * valueOr(lights, "self_light", 0.4f);
    bulbSize_ = valueOr(lights, "bulb_size", bulbSize_);
    const float spacing = std::max(0.05f, valueOr(lights, "bulb_spacing", 0.5f)) * metre;
    const float heightFraction = valueOr(lights, "bulb_height", 0.62f);
    const float standOff = 0.03f * metre;

    for (Car& car : cars_) {
        if (car.wheels.empty()) continue;   // couplers
        const float y = glm::mix(car.boundsMin.y, car.boundsMax.y, heightFraction);
        const float length = car.boundsMax.x - car.boundsMin.x;
        const int count = std::max(1, static_cast<int>(length / spacing));
        for (int i = 0; i < count; ++i) {
            const float x = car.boundsMin.x + length * (static_cast<float>(i) + 0.5f) / count;
            for (float side : {-1.0f, 1.0f}) {
                // Out sideways from the car's centre line to its skin at this point
                float skin = -1.0f;
                for (const Mesh* mesh : car.body) {
                    skin = std::max(skin, furthestHit(*mesh, glm::vec3(x, y, 0.0f), glm::vec3(0.0f, 0.0f, side)));
                }
                if (skin > 0.0f) car.bulbs.push_back(glm::vec3(x, y, side * (skin + standOff)));
            }
        }
    }

    // Headlamp: on the front face of the first car (the engine), found by looking forward
    // (-X) along its centre line at the given height
    const Car& engine = cars_.front();
    const float lampHeight = valueOr(lights, "headlamp_height_cm", 19.0f);
    float front = -1.0f;
    const glm::vec3 from((engine.boundsMin.x + engine.boundsMax.x) * 0.5f, lampHeight, 0.0f);
    for (const Mesh* mesh : engine.body) {
        front = std::max(front, furthestHit(*mesh, from, glm::vec3(-1.0f, 0.0f, 0.0f)));
    }
    if (front > 0.0f) {
        haveHeadlamp_ = true;
        headlamp_ = from + glm::vec3(-(front + standOff), 0.0f, 0.0f);
    }
    headlampColor_ = vec3Or(lights, "headlamp_color", headlampColor_);
    headlampBrightness_ = valueOr(lights, "headlamp_brightness", headlampBrightness_);
    headlampSize_ = valueOr(lights, "headlamp_size", headlampSize_);
    headlampBeam_ = valueOr(lights, "headlamp_beam", headlampBeam_);
}

glm::mat4 Train::carToVillage(const Car& car, float time) const {
    const float trainAt = start_ + direction_ * speed_ * time;

    // The model's front is at -X, so points with smaller X are further along the loop
    glm::vec3 front, rear;
    float frontHeading, rearHeading;
    track_->sample(trainAt - direction_ * car.frontX, front, frontHeading);
    track_->sample(trainAt - direction_ * car.rearX, rear, rearHeading);

    // Turn the car so its +X axis runs from the front point to the rear point
    const glm::vec3 along = rear - front;
    const float yaw = glm::length(along) > 1e-3f
        ? glm::degrees(std::atan2(-along.z, along.x))
        : -frontHeading + (direction_ > 0.0f ? 180.0f : 0.0f);
    const glm::vec3 middle = (front + rear) * 0.5f + glm::vec3(0.0f, railTop_, 0.0f);
    return track_->toVillage()
        * glm::translate(glm::mat4(1.0f), middle)
        * rotateY(yaw)
        * glm::translate(glm::mat4(1.0f), glm::vec3(-(car.frontX + car.rearX) * 0.5f, 0.0f, 0.0f));
}

void Train::update(float time, std::vector<DrawItem>& out) const {
    const float travelled = speed_ * time;
    for (const Car& car : cars_) {
        const glm::mat4 toVillage = carToVillage(car, time);

        for (Mesh* mesh : car.body) {
            out.push_back({mesh, toVillage, glm::mat4(1.0f), 0.0f, false, selfLight_});
        }
        for (const Wheel& wheel : car.wheels) {
            // Rolling without slipping: the wheel turns through distance / radius
            const float angle = wheel.radius > 1e-3f ? std::fmod(travelled / wheel.radius, kTwoPi) : 0.0f;
            const glm::mat4 spin = glm::translate(glm::mat4(1.0f), wheel.centre)
                * glm::rotate(glm::mat4(1.0f), angle, glm::vec3(0.0f, 0.0f, 1.0f))
                * glm::translate(glm::mat4(1.0f), -wheel.centre);
            out.push_back({wheel.mesh, toVillage, spin, 0.0f, false, selfLight_});
        }
    }
}

void Train::buildLights(const EffectFrame& frame, const LightString& string, ParticleList& out) const {
    if (!lights_) return;
    const float worldPerMetre = frame.worldPerMetre;
    const float lightTime = frame.time + 2.0f;  // out of step with the trees

    int bulb = 0;
    for (size_t i = 0; i < cars_.size(); ++i) {
        const Car& car = cars_[i];
        const glm::mat4 carToWorld = frame.villageToWorld * carToVillage(car, frame.time);
        for (const glm::vec3& point : car.bulbs) {
            // The two sides of a car share a number, so they blink together
            const int number = bulb++ / 2;
            const float level = string.level(number, lightTime);
            if (level < 0.02f) continue;
            addParticle(out, glm::vec3(carToWorld * glm::vec4(point, 1.0f)), bulbSize_ * worldPerMetre,
                glm::vec4(string.color(number), level), frame.right, frame.up);
        }
        if (i == 0 && haveHeadlamp_) {
            const glm::vec3 lamp = glm::vec3(carToWorld * glm::vec4(headlamp_, 1.0f));
            const glm::vec3 ahead = glm::normalize(glm::vec3(carToWorld * glm::vec4(-1.0f, 0.0f, 0.0f, 0.0f)));
            // The beam: wider, fainter glows stepping out in front of the lamp
            for (int step = 1; step <= 4 && headlampBeam_ > 0.0f; ++step) {
                addParticle(out, lamp + ahead * (0.7f * static_cast<float>(step) * worldPerMetre),
                    (0.6f + 0.55f * static_cast<float>(step)) * worldPerMetre,
                    glm::vec4(headlampColor_, headlampBeam_ / static_cast<float>(step)), frame.right, frame.up);
            }
            addParticle(out, lamp, headlampSize_ * worldPerMetre,
                glm::vec4(headlampColor_ * headlampBrightness_, 1.0f), frame.right, frame.up);
        }
    }
}

// Puff k left the chimney `age` seconds ago, from wherever the chimney was then, and has
// been rising and spreading since.
void Train::buildSmoke(const EffectFrame& frame, ParticleList& out) const {
    if (!smoke_ || cars_.empty()) return;
    const float time = frame.time;
    struct Puff { glm::vec3 world; float size; float alpha; float depth; };
    std::vector<Puff> puffs;
    puffs.reserve(smokePuffs_);
    for (int k = 0; k < smokePuffs_; ++k) {
        const float offset = smokeLife_ * static_cast<float>(k) / static_cast<float>(smokePuffs_);
        const float age = std::fmod(time + offset, smokeLife_);
        const float born = time - age;
        if (born < 0.0f) continue;      // not puffed yet
        const float life = age / smokeLife_;

        // Each puff keeps its own small sideways drift for its whole life
        const float wobble = static_cast<float>(k) * 2.399f + std::floor((time + offset) / smokeLife_) * 1.7f;
        const glm::vec3 drift(std::sin(wobble) * 0.45f, 0.0f, std::cos(wobble * 1.3f) * 0.45f);

        const glm::vec3 chimney = glm::vec3(carToVillage(cars_.front(), born) * glm::vec4(chimney_, 1.0f));
        const glm::vec3 village = chimney
            + (glm::vec3(0.0f, smokeRise_ * age * (1.0f - 0.35f * life), 0.0f) + drift * age) * kCmPerMetre;
        const glm::vec3 world = frame.toWorld(village);
        const float size = glm::mix(smokeSize_.x, smokeSize_.y, std::sqrt(life)) * frame.worldPerMetre;
        const float alpha = smokeOpacity_ * (1.0f - life) * glm::smoothstep(0.0f, 0.08f, life);
        puffs.push_back({world, size, alpha, (frame.view * glm::vec4(world, 1.0f)).z});
    }
    // Furthest first, so nearer puffs blend over the ones behind
    std::sort(puffs.begin(), puffs.end(), [](const Puff& a, const Puff& b) { return a.depth < b.depth; });
    for (const Puff& puff : puffs) {
        addParticle(out, puff.world, puff.size, glm::vec4(smokeColor_, puff.alpha), frame.right, frame.up);
    }
}

} // namespace christmas
