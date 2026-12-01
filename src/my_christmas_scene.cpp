#include <my_christmas_scene.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <tuple>

#include <glm/gtc/matrix_transform.hpp>
#include <yaml-cpp/yaml.h>

namespace {

const float kCmPerMetre = 100.0f;
const glm::vec3 kUp(0.0f, 1.0f, 0.0f);

// Map coordinates (metres, x east / y north) plus a height -> village space (cm, Y-up)
glm::vec3 mapToVillage(float x, float y, float height = 0.0f) {
    return glm::vec3(x, height, -y) * kCmPerMetre;
}

glm::mat4 rotateY(float degrees) {
    return glm::rotate(glm::mat4(1.0f), glm::radians(degrees), kUp);
}

template <typename T>
T valueOr(const YAML::Node& node, const char* key, const T& fallback) {
    return node[key] ? node[key].as<T>() : fallback;
}

glm::vec3 vec3Or(const YAML::Node& node, const char* key, glm::vec3 fallback) {
    if (!node[key]) return fallback;
    auto values = node[key].as<std::vector<float>>();
    return values.size() == 3 ? glm::vec3(values[0], values[1], values[2]) : fallback;
}

glm::vec2 vec2Or(const YAML::Node& node, const char* key, glm::vec2 fallback) {
    if (!node[key]) return fallback;
    auto values = node[key].as<std::vector<float>>();
    return values.size() == 2 ? glm::vec2(values[0], values[1]) : fallback;
}

// The furthest point at which a ray hits a mesh, as a distance along the ray (-1 if it misses)
float furthestHit(const Mesh& mesh, const glm::vec3& origin, const glm::vec3& dir) {
    float furthest = -1.0f;
    for (size_t i = 0; i + 2 < mesh.indices_.size(); i += 3) {
        const glm::vec3& a = mesh.vertices_[mesh.indices_[i]].position;
        const glm::vec3 edge1 = mesh.vertices_[mesh.indices_[i + 1]].position - a;
        const glm::vec3 edge2 = mesh.vertices_[mesh.indices_[i + 2]].position - a;
        // Moller-Trumbore ray/triangle intersection
        const glm::vec3 p = glm::cross(dir, edge2);
        const float det = glm::dot(edge1, p);
        if (std::fabs(det) < 1e-8f) continue;
        const glm::vec3 s = origin - a;
        const float u = glm::dot(s, p) / det;
        if (u < 0.0f || u > 1.0f) continue;
        const glm::vec3 q = glm::cross(s, edge1);
        const float v = glm::dot(dir, q) / det;
        if (v < 0.0f || u + v > 1.0f) continue;
        const float t = glm::dot(edge2, q) / det;
        if (t > furthest) furthest = t;
    }
    return furthest;
}

// A repeatable random number from 0 to 1 for a pair of whole numbers
float hash01(unsigned int a, unsigned int b) {
    unsigned int n = a * 374761393u + b * 668265263u + 0x9e3779b9u;
    n = (n ^ (n >> 13)) * 1274126177u;
    n ^= n >> 16;
    return static_cast<float>(n & 0xffffffu) / 16777216.0f;
}

} // namespace

ChristmasScene::~ChristmasScene() {
    glDeleteFramebuffers(2, bloomFbo_);
    glDeleteTextures(2, bloomTex_);
    glDeleteRenderbuffers(1, &bloomDepth_);
    glDeleteVertexArrays(1, &fullscreenVao_);
    glDeleteVertexArrays(1, &particleVao_);
    glDeleteBuffers(1, &particleVbo_);
    glDeleteVertexArrays(1, &globeVao_);
    glDeleteBuffers(1, &globeVbo_);
    glDeleteVertexArrays(1, &auroraVao_);
    glDeleteBuffers(1, &auroraVbo_);
}

ChristmasScene::ChristmasScene(const CLIOptions& options) {
    YAML::Node config = YAML::LoadFile(options.christmasConfigPath);

    const std::string vertexShaderPath = valueOr(config, "vertex_shader_path", options.earthVertexShaderPath);
    const std::string fragmentShaderPath = valueOr(config, "fragment_shader_path", std::string("shaders/village_shader.fs"));
    shader_ = std::make_unique<Shader>(vertexShaderPath.c_str(), fragmentShaderPath.c_str());

    unitsPerMetre_ = valueOr(config, "units_per_metre", unitsPerMetre_);
    tiltDeg_ = valueOr(config, "tilt_deg", tiltDeg_);
    spinDegPerSec_ = valueOr(config, "spin_deg_per_sec", spinDegPerSec_);
    spinDeg_ = valueOr(config, "spin_start_deg", 0.0f);
    villageModelDir_ = valueOr(config, "village_model_dir", villageModelDir_);
    lightDirection_ = vec3Or(config, "light_direction", lightDirection_);
    lightColor_ = vec3Or(config, "light_color", lightColor_);
    skyColor_ = vec3Or(config, "sky_color", skyColor_);
    groundColor_ = vec3Or(config, "ground_color", groundColor_);

    backgroundTint_ = vec3Or(config, "background_tint", backgroundTint_);
    backgroundSaturation_ = valueOr(config, "background_saturation", backgroundSaturation_);
    glowBrightness_ = valueOr(config, "glow_brightness", glowBrightness_);
    bloomStrength_ = valueOr(config, "bloom_strength", bloomStrength_);
    bloomSpread_ = valueOr(config, "bloom_spread", bloomSpread_);
    bloomPasses_ = std::max(1, valueOr(config, "bloom_passes", bloomPasses_));
    if (bloomStrength_ > 0.0f) {
        bloomShader_ = std::make_unique<Shader>(
            valueOr(config, "bloom_vertex_shader_path", std::string("shaders/fullscreen.vs")).c_str(),
            valueOr(config, "bloom_fragment_shader_path", std::string("shaders/bloom.fs")).c_str());
        glGenVertexArrays(1, &fullscreenVao_);
    }

    const std::string anchor = valueOr(config, "anchor", std::string("hand"));
    if (anchor == "marker") {
        setupMarker(config["marker"]);
    } else if (anchor != "hand") {
        std::cout << "Christmas scene: unknown anchor '" << anchor << "' (expected 'marker' or 'hand'); using hand" << std::endl;
    }

    if (config["models"]) {
        for (const auto& entry : config["models"]) {
            modelPaths_[entry.first.as<std::string>()] = entry.second.as<std::string>();
        }
    }

    if (config["layout"]) buildLayout(config["layout"]);
    if (config["track"]) buildTrack(config["track"]);
    if (config["sleigh"]) setupSleigh(config["sleigh"]);
    if (config["skaters"]) setupSkaters(config["skaters"]);
    if (config["snow_globe"]) setupGlobe(config["snow_globe"]);
    if (config["lamp_light"]) setupLampLight(config["lamp_light"]);
    if (config["tree_lights"]) setupTreeLights(config["tree_lights"]);
    if (config["big_tree"]) setupBigTree(config["big_tree"]);
    if (lightColors_.empty()) {
        lightColors_ = {{1.0f, 0.20f, 0.15f}, {1.0f, 0.75f, 0.20f}, {0.20f, 0.90f, 0.35f}, {0.25f, 0.55f, 1.0f}};
    }
    setupAtmosphere(config);

    if (!missingFiles_.empty()) {
        std::cout << "Christmas scene: " << missingFiles_.size() << " model file(s) not found and skipped.\n"
                  << "  The WillowBoxArt pack isn't stored in this repo; see CREDITS.md for where to\n"
                  << "  download it and extract it to 3d_models/christmas/willowboxart/.\n";
    }
    std::cout << "Christmas scene: " << instances_.size() << " objects placed, "
              << models_.size() << " model files loaded." << std::endl;
}

void ChristmasScene::setupMarker(const YAML::Node& marker) {
    if (!MarkerTracker::available()) {
        std::cout << "Christmas scene: this build has no marker tracking (needs OpenCV 4.7 or newer); "
                  << "the village will follow the hand instead." << std::endl;
        return;
    }
    MarkerSettings settings;
    float villageScale = 0.01f;
    float rotDeg = 0.0f;
    glm::vec2 centre(0.0f);
    if (marker) {
        settings.dictionary = valueOr(marker, "dictionary", settings.dictionary);
        settings.id = valueOr(marker, "id", settings.id);
        settings.sideMetres = valueOr(marker, "side_mm", settings.sideMetres * 1000.0f) / 1000.0f;
        settings.cameraFovDeg = valueOr(marker, "camera_fov_deg", settings.cameraFovDeg);
        settings.smoothingSeconds = valueOr(marker, "smoothing_seconds", settings.smoothingSeconds);
        settings.holdSeconds = valueOr(marker, "hold_seconds", settings.holdSeconds);
        villageScale = valueOr(marker, "village_scale", villageScale);
        rotDeg = valueOr(marker, "rot_deg", rotDeg);
        centre = vec2Or(marker, "centre", centre);
    }
    markerTracker_ = std::make_unique<MarkerTracker>(settings);

    // Marker space has z coming up out of the page and y towards the top of the marker, so
    // stand the village's up axis (y) on z; village north then points to the marker's top.
    villageToMarker_ = glm::rotate(glm::mat4(1.0f), glm::radians(90.0f), glm::vec3(1.0f, 0.0f, 0.0f))
        * rotateY(rotDeg)
        * glm::scale(glm::mat4(1.0f), glm::vec3(villageScale / kCmPerMetre))
        * glm::translate(glm::mat4(1.0f), -mapToVillage(centre.x, centre.y));

    std::cout << "Christmas scene: anchored to ArUco marker " << settings.id << " (" << settings.dictionary
              << ", " << settings.sideMetres * 1000.0f << " mm), village at 1:" << 1.0f / villageScale << std::endl;
}

Model* ChristmasScene::getModel(const std::string& name) {
    auto named = modelPaths_.find(name);
    // Names without an entry under `models:` are generated village assets
    const std::string path = named != modelPaths_.end()
        ? named->second
        : villageModelDir_ + "/" + name + ".obj";
    return getModelByPath(path, name);
}

Model* ChristmasScene::getModelByPath(const std::string& path, const std::string& label) {
    auto loaded = models_.find(path);
    if (loaded != models_.end()) {
        return loaded->second.get();
    }
    if (missingFiles_.count(path)) {
        return nullptr;
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        std::cout << "Christmas scene: missing model file " << path << std::endl;
        missingFiles_.insert(path);
        return nullptr;
    }
    auto model = std::make_unique<Model>(path, label);
    if (!model->isLoaded()) {
        missingFiles_.insert(path);
        return nullptr;
    }
    Model* raw = model.get();
    models_[path] = std::move(model);
    return raw;
}

void ChristmasScene::buildLayout(const YAML::Node& layout) {
    for (const auto& item : layout) {
        const std::string name = item["model"].as<std::string>();
        Model* model = getModel(name);
        if (!model) continue;

        const glm::vec2 at = vec2Or(item, "at", glm::vec2(0.0f));
        const float height = valueOr(item, "height", 0.0f);
        const float rot = valueOr(item, "rot", 0.0f);
        const float scale = valueOr(item, "scale", 1.0f);

        glm::mat4 transform = glm::translate(glm::mat4(1.0f), mapToVillage(at.x, at.y, height))
            * rotateY(rot)
            * glm::scale(glm::mat4(1.0f), glm::vec3(scale));
        instances_.push_back({model, transform});
    }
}

// Lays track pieces end to end. Each piece starts at its own origin heading along +X and
// says where it ends (`end` in cm, `heading` change in degrees, positive turning towards +Z),
// which is the connection data the WillowBoxArt track kit ships with.
void ChristmasScene::buildTrack(const YAML::Node& track) {
    struct Piece { std::string path; glm::vec2 end{0.0f}; float heading = 0.0f; };
    trackPath_.clear();
    trackLength_ = 0.0f;
    struct Placed { const Piece* piece; glm::vec3 pos; float heading; };

    std::map<std::string, Piece> pieces;
    for (const auto& entry : track["pieces"]) {
        Piece piece;
        piece.path = entry.second["path"].as<std::string>();
        piece.end = vec2Or(entry.second, "end", glm::vec2(0.0f));
        piece.heading = valueOr(entry.second, "heading", 0.0f);
        pieces[entry.first.as<std::string>()] = piece;
    }

    // Walk the sequence in the kit's own units, starting at the origin
    std::vector<Placed> placed;
    glm::vec3 pos(0.0f);
    float heading = 0.0f;
    for (const auto& step : track["sequence"]) {
        const std::string name = step.as<std::string>();
        auto found = pieces.find(name);
        if (found == pieces.end()) {
            std::cout << "Christmas scene: unknown track piece '" << name << "' in sequence" << std::endl;
            continue;
        }
        const Piece& piece = found->second;
        placed.push_back({&piece, pos, heading});

        // The same piece as a stretch of path: a straight, or an arc that turns through
        // `heading` degrees and spans the chord from the piece's start to its end
        TrackSegment segment;
        segment.start = pos;
        segment.heading = heading;
        segment.startDistance = trackLength_;
        const float chord = glm::length(piece.end);
        const float turn = glm::radians(piece.heading);
        if (std::fabs(turn) < 1e-4f) {
            segment.length = chord;
        } else {
            segment.radius = chord / (2.0f * std::sin(turn * 0.5f));
            segment.length = segment.radius * turn;
        }
        trackPath_.push_back(segment);
        trackLength_ += segment.length;
        // A heading of h points along (cos h, 0, sin h), which is a rotation of -h about Y
        pos += glm::vec3(rotateY(-heading) * glm::vec4(piece.end.x, 0.0f, piece.end.y, 0.0f));
        heading += piece.heading;
    }
    if (placed.empty()) return;

    const float gap = glm::length(pos);
    const float turned = std::fmod(std::fabs(heading), 360.0f);
    if (gap > 1.0f || (turned > 0.5f && turned < 359.5f)) {
        std::cout << "Christmas scene: track doesn't close into a loop (gap " << gap
                  << " cm, heading off by " << turned << " deg)" << std::endl;
    }

    // Centre the loop on its joints, then scale it up and drop it into the village
    glm::vec3 centroid(0.0f);
    for (const Placed& p : placed) centroid += p.pos;
    centroid /= static_cast<float>(placed.size());

    const float scale = valueOr(track, "scale", 1.0f);
    const glm::vec2 centre = vec2Or(track, "centre", glm::vec2(0.0f));
    trackToVillage_ = glm::translate(glm::mat4(1.0f), mapToVillage(centre.x, centre.y, valueOr(track, "height", 0.0f)))
        * rotateY(valueOr(track, "rot", 0.0f))
        * glm::scale(glm::mat4(1.0f), glm::vec3(scale))
        * glm::translate(glm::mat4(1.0f), -centroid);

    for (const Placed& p : placed) {
        Model* model = getModelByPath(p.piece->path, "Track piece");
        if (!model) continue;
        instances_.push_back({model, trackToVillage_ * glm::translate(glm::mat4(1.0f), p.pos) * rotateY(-p.heading)});
    }

    if (track["train"]) setupTrain(track["train"]);
}

// Where the loop is, `distance` cm along it (wraps round), in the track kit's space
void ChristmasScene::sampleTrack(float distance, glm::vec3& position, float& headingDeg) const {
    position = glm::vec3(0.0f);
    headingDeg = 0.0f;
    if (trackPath_.empty() || trackLength_ <= 0.0f) return;

    distance = std::fmod(distance, trackLength_);
    if (distance < 0.0f) distance += trackLength_;

    const TrackSegment* segment = &trackPath_.back();
    for (const TrackSegment& candidate : trackPath_) {
        if (distance < candidate.startDistance + candidate.length) {
            segment = &candidate;
            break;
        }
    }
    const float along = distance - segment->startDistance;

    glm::vec3 local(along, 0.0f, 0.0f);
    float turned = 0.0f;
    if (segment->radius != 0.0f) {
        turned = along / segment->radius;   // radians, signed like the radius
        local = glm::vec3(segment->radius * std::sin(turned), 0.0f, segment->radius * (1.0f - std::cos(turned)));
    }
    position = segment->start + glm::vec3(rotateY(-segment->heading) * glm::vec4(local, 0.0f));
    headingDeg = segment->heading + glm::degrees(turned);
}

// Splits the train model into cars by object name and finds each car's wheels
void ChristmasScene::setupTrain(const YAML::Node& train) {
    Model* model = getModelByPath(train["path"].as<std::string>(), "Train");
    if (!model || trackPath_.empty()) return;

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
    trainCars_.assign(carNames.size() + 1, TrainCar{});
    std::vector<Bounds> carBounds(trainCars_.size());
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
            trainCars_[car].wheels.push_back({&mesh, (b.min + b.max) * 0.5f, (b.max.y - b.min.y) * 0.5f});
        } else {
            trainCars_[car].body.push_back(&mesh);
        }
    }
    for (size_t i = 0; i < trainCars_.size(); ++i) {
        TrainCar& car = trainCars_[i];
        // Hold a car on the track by its first and last axles; a part without wheels
        // (a coupler) by its two ends
        car.frontX = carBounds[i].min.x;
        car.rearX = carBounds[i].max.x;
        car.boundsMin = carBounds[i].min;
        car.boundsMax = carBounds[i].max;
        if (!car.wheels.empty()) {
            car.frontX = 1e30f;
            car.rearX = -1e30f;
            for (const TrainWheel& wheel : car.wheels) {
                car.frontX = std::min(car.frontX, wheel.centre.x);
                car.rearX = std::max(car.rearX, wheel.centre.x);
            }
        }
    }
    trainCars_.erase(std::remove_if(trainCars_.begin(), trainCars_.end(),
        [](const TrainCar& car) { return car.body.empty() && car.wheels.empty(); }), trainCars_.end());

    // Speeds and distances are kept in the kit's own cm; the whole loop is scaled up afterwards
    const float trackScale = glm::length(glm::vec3(trackToVillage_[0])) ;
    trainSpeed_ = valueOr(train, "speed", 0.0f) * kCmPerMetre / trackScale;
    trainDirection_ = valueOr(train, "reverse", false) ? -1.0f : 1.0f;
    railTop_ = valueOr(train, "rail_top_cm", railTop_);
    const size_t startPiece = std::min(trackPath_.size() - 1, static_cast<size_t>(valueOr(train, "on_piece", 0)));
    trainStart_ = trackPath_[startPiece].startDistance + trackPath_[startPiece].length * 0.5f;

    if (train["lights"]) setupTrainLights(train["lights"]);

    // Smoke comes out of a point on the first car (the engine, if `cars` lists it first)
    if (train["smoke"] && !trainCars_.empty()) {
        const YAML::Node& smoke = train["smoke"];
        smokeEnabled_ = valueOr(smoke, "enabled", true);
        smokeCar_ = 0;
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
void ChristmasScene::setupTrainLights(const YAML::Node& lights) {
    trainLights_ = valueOr(lights, "enabled", true);
    if (!trainLights_ || trainCars_.empty()) return;

    const float trackScale = glm::length(glm::vec3(trackToVillage_[0]));
    const float metre = kCmPerMetre / trackScale;       // one village metre in the model's cm
    trainSelfLight_ = vec3Or(lights, "self_light_color", glm::vec3(1.0f, 0.85f, 0.6f)) * valueOr(lights, "self_light", 0.4f);
    trainBulbSize_ = valueOr(lights, "bulb_size", trainBulbSize_);
    const float spacing = std::max(0.05f, valueOr(lights, "bulb_spacing", 0.5f)) * metre;
    const float heightFraction = valueOr(lights, "bulb_height", 0.62f);
    const float standOff = 0.03f * metre;

    for (TrainCar& car : trainCars_) {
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
    const TrainCar& engine = trainCars_.front();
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

// Adds this frame's train bulbs and headlamp to lightVertices_
void ChristmasScene::buildTrainLights(const glm::mat4& villageToWorld, const glm::vec3& right,
                                      const glm::vec3& up, float time) {
    if (!trainLights_) return;
    const float worldPerMetre = glm::length(glm::vec3(villageToWorld[0])) * kCmPerMetre;
    const int colorCount = std::max(1, static_cast<int>(lightColors_.size()));
    const float lightTime = time + 2.0f;
    const LightPattern pattern = lightPatterns_.empty() ? LightPattern::Steady
        : lightPatterns_[static_cast<size_t>(lightTime / lightPatternSeconds_) % lightPatterns_.size()];

    int bulb = 0;
    for (size_t i = 0; i < trainCars_.size(); ++i) {
        const TrainCar& car = trainCars_[i];
        const glm::mat4 carToWorld = villageToWorld * carToVillage(car, time);
        for (const glm::vec3& point : car.bulbs) {
            // The two sides of a car share a number, so they blink together
            const int number = bulb++ / 2;
            const float level = bulbLevel(pattern, number, colorCount, lightTime);
            if (level < 0.02f) continue;
            addParticleTo(lightVertices_, glm::vec3(carToWorld * glm::vec4(point, 1.0f)), trainBulbSize_ * worldPerMetre,
                glm::vec4(lightColors_[number % colorCount] * lightBrightness_, level), right, up);
        }
        if (i == 0 && haveHeadlamp_) {
            const glm::vec3 lamp = glm::vec3(carToWorld * glm::vec4(headlamp_, 1.0f));
            const glm::vec3 ahead = glm::normalize(glm::vec3(carToWorld * glm::vec4(-1.0f, 0.0f, 0.0f, 0.0f)));
            // The beam: wider, fainter glows stepping out in front of the lamp
            for (int step = 1; step <= 4 && headlampBeam_ > 0.0f; ++step) {
                addParticleTo(lightVertices_, lamp + ahead * (0.7f * static_cast<float>(step) * worldPerMetre),
                    (0.6f + 0.55f * static_cast<float>(step)) * worldPerMetre,
                    glm::vec4(headlampColor_, headlampBeam_ / static_cast<float>(step)), right, up);
            }
            addParticleTo(lightVertices_, lamp, headlampSize_ * worldPerMetre,
                glm::vec4(headlampColor_ * headlampBrightness_, 1.0f), right, up);
        }
    }
}

// Where a car is at a given time: held on the track by two points along its length
glm::mat4 ChristmasScene::carToVillage(const TrainCar& car, float time) const {
    const float trainAt = trainStart_ + trainDirection_ * trainSpeed_ * time;

    // The model's front is at -X, so points with smaller X are further along the loop
    glm::vec3 front, rear;
    float frontHeading, rearHeading;
    sampleTrack(trainAt - trainDirection_ * car.frontX, front, frontHeading);
    sampleTrack(trainAt - trainDirection_ * car.rearX, rear, rearHeading);

    // Turn the car so its +X axis runs from the front point to the rear point
    const glm::vec3 along = rear - front;
    const float yaw = glm::length(along) > 1e-3f
        ? glm::degrees(std::atan2(-along.z, along.x))
        : -frontHeading + (trainDirection_ > 0.0f ? 180.0f : 0.0f);
    const glm::vec3 middle = (front + rear) * 0.5f + glm::vec3(0.0f, railTop_, 0.0f);
    return trackToVillage_
        * glm::translate(glm::mat4(1.0f), middle)
        * rotateY(yaw)
        * glm::translate(glm::mat4(1.0f), glm::vec3(-(car.frontX + car.rearX) * 0.5f, 0.0f, 0.0f));
}

// The sleigh with Santa aboard, and reindeer in pairs out in front
void ChristmasScene::setupSleigh(const YAML::Node& sleigh) {
    flightCentre_ = vec2Or(sleigh, "centre", flightCentre_);
    flightRadius_ = valueOr(sleigh, "radius", flightRadius_);
    flightHeight_ = valueOr(sleigh, "height", flightHeight_);
    flightDegPerSec_ = valueOr(sleigh, "deg_per_sec", flightDegPerSec_);
    flightStartDeg_ = valueOr(sleigh, "start_deg", flightStartDeg_);
    flightBankDeg_ = valueOr(sleigh, "bank_deg", flightBankDeg_);
    flightWave_ = valueOr(sleigh, "wave_height", flightWave_);
    bobHeight_ = valueOr(sleigh, "bob_height", bobHeight_);
    bobPitchDeg_ = valueOr(sleigh, "bob_pitch_deg", bobPitchDeg_);
    bobPeriod_ = valueOr(sleigh, "bob_period", bobPeriod_);

    const float scale = valueOr(sleigh, "scale", 1.0f);
    if (Model* model = getModel(valueOr(sleigh, "model", std::string("sleigh")))) {
        sleighFlyer_ = static_cast<int>(flyers_.size());
        flyers_.push_back({model, 0.0f, glm::vec3(0.0f), scale, 0.0f, 0.0f});
    }
    if (Model* model = getModel(valueOr(sleigh, "rider", std::string("santa")))) {
        const glm::vec3 seat = vec3Or(sleigh, "rider_offset", glm::vec3(0.0f, 0.5f, 0.0f));
        flyers_.push_back({model, 0.0f, seat, scale * valueOr(sleigh, "rider_scale", 1.0f), 0.0f, 0.0f});
    }
    if (Model* model = getModel(valueOr(sleigh, "team", std::string("reindeer")))) {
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
        sleighLights_ = valueOr(lights, "enabled", true);
        const glm::vec3 warm = vec3Or(lights, "lamp_color", lampColor_);
        lampColor_ = warm;
        sleighSelfLight_ = warm * valueOr(lights, "self_light", 0.45f);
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
        if (!sleighLights_) sleighSelfLight_ = glm::vec3(0.0f);
    }
}

// This frame's sleigh lamps and rope lights go into lightVertices_ (so they get a halo);
// the ropes themselves go into particleVertices_ as thin camera-facing strips.
void ChristmasScene::buildSleighLights(const glm::mat4& villageToWorld, const glm::vec3& right,
                                       const glm::vec3& up, const glm::vec3& cameraPos, float time) {
    if (!sleighLights_ || sleighFlyer_ < 0 || flyerTransforms_.size() != flyers_.size()) return;
    const float worldPerMetre = glm::length(glm::vec3(villageToWorld[0])) * kCmPerMetre;
    const glm::mat4& sleighToVillage = flyerTransforms_[sleighFlyer_];
    auto toWorld = [&villageToWorld](const glm::vec3& village) {
        return glm::vec3(villageToWorld * glm::vec4(village, 1.0f));
    };
    const glm::vec3 villageUp = glm::normalize(glm::vec3(villageToWorld * glm::vec4(0.0f, 1.0f, 0.0f, 0.0f)));

    // --- Lamps: a bright dot each, with a wide faint pool of light hanging beneath ---
    for (const glm::vec3& point : lampPoints_) {
        const glm::vec3 world = toWorld(glm::vec3(sleighToVillage * glm::vec4(point, 1.0f)));
        if (lampBeam_ > 0.0f) {
            for (int step = 1; step <= 3; ++step) {
                const float drop = 0.45f * static_cast<float>(step);
                addParticleTo(lightVertices_, world - villageUp * (drop * worldPerMetre),
                    (0.7f + 0.5f * static_cast<float>(step)) * worldPerMetre,
                    glm::vec4(lampColor_, lampBeam_ / static_cast<float>(step)), right, up);
            }
        }
        addParticleTo(lightVertices_, world, lampSize_ * worldPerMetre,
            glm::vec4(lampColor_ * lampBrightness_, 1.0f), right, up);
    }

    // --- Ropes: sleigh -> first reindeer -> next reindeer..., one line down each side ---
    const int colorCount = std::max(1, static_cast<int>(lightColors_.size()));
    const float ropeTime = time + 4.0f;
    const LightPattern pattern = lightPatterns_.empty() ? LightPattern::Steady
        : lightPatterns_[static_cast<size_t>(ropeTime / lightPatternSeconds_) % lightPatterns_.size()];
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
                    glm::vec3 across = glm::cross(direction, cameraPos - previous);
                    const float acrossLength = glm::length(across);
                    if (acrossLength > 1e-9f) {
                        across *= 0.5f * ropeWidth_ * worldPerMetre / acrossLength;
                        const glm::vec4 color(ropeColor_, 1.0f);
                        const ParticleVertex corners[4] = {
                            {previous - across, {0.0f, 0.0f}, color}, {point - across, {0.0f, 0.0f}, color},
                            {point + across, {0.0f, 0.0f}, color}, {previous + across, {0.0f, 0.0f}, color},
                        };
                        for (int index : {0, 1, 2, 0, 2, 3}) particleVertices_.push_back(corners[index]);
                    }

                    // Bulbs at even distances along the rope
                    float walked = 0.0f;
                    const float lengthMetres = length / worldPerMetre;
                    while (sinceBulb + (lengthMetres - walked) >= ropeBulbSpacing_) {
                        walked += ropeBulbSpacing_ - sinceBulb;
                        sinceBulb = 0.0f;
                        const float level = bulbLevel(pattern, bulb, colorCount, ropeTime);
                        if (level >= 0.02f) {
                            addParticleTo(lightVertices_, previous + direction * (walked / lengthMetres),
                                ropeBulbSize_ * worldPerMetre,
                                glm::vec4(lightColors_[bulb % colorCount] * lightBrightness_, level), right, up);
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

void ChristmasScene::setupSkaters(const YAML::Node& skaters) {
    skateCentre_ = vec2Or(skaters, "centre", skateCentre_);
    skateInner_ = valueOr(skaters, "inner_radius", skateInner_);
    skateOuter_ = valueOr(skaters, "outer_radius", skateOuter_);
    skateStartDeg_ = valueOr(skaters, "start_deg", skateStartDeg_);
    skateEndDeg_ = valueOr(skaters, "end_deg", skateEndDeg_);
    skateHeight_ = valueOr(skaters, "height", skateHeight_);
    skateSwayDeg_ = valueOr(skaters, "sway_deg", skateSwayDeg_);
    skateStride_ = std::max(0.1f, valueOr(skaters, "stride", skateStride_));
    if (!skaters["list"]) return;
    for (const auto& item : skaters["list"]) {
        Model* model = getModel(item["model"].as<std::string>());
        if (!model) continue;
        const float index = static_cast<float>(skaters_.size());
        skaters_.push_back({model, valueOr(item, "speed", 3.0f), valueOr(item, "lane", 0.0f),
            valueOr(item, "start", 0.0f), valueOr(item, "scale", 1.0f), 0.31f * index});
    }
}

// Where a skater is at a given time
glm::mat4 ChristmasScene::skaterToVillage(const Skater& skater, float time) const {
    const float kPi = 3.14159265359f;
    const float mid = (skateInner_ + skateOuter_) * 0.5f;
    const float half = (skateOuter_ - skateInner_) * 0.5f;
    const float a0 = glm::radians(skateStartDeg_);
    const float a1 = glm::radians(skateEndDeg_);

    // The loop's centre line, in four pieces
    const float outerLength = skateOuter_ * (a1 - a0);
    const float turnLength = kPi * half;
    const float innerLength = skateInner_ * (a1 - a0);
    const float total = outerLength + innerLength + 2.0f * turnLength;
    float s = std::fmod(skater.start * total + skater.speed * time, total);
    if (s < 0.0f) s += total;

    // Point on the centre line, direction of travel, and the direction away from the
    // inside of the loop (which is where a positive lane offset goes)
    glm::vec2 point, travel, outside;
    auto radial = [](float a) { return glm::vec2(std::cos(a), std::sin(a)); };
    auto tangent = [](float a) { return glm::vec2(-std::sin(a), std::cos(a)); };
    if (s < outerLength) {
        const float a = a0 + s / skateOuter_;
        point = radial(a) * skateOuter_;
        travel = tangent(a);
        outside = radial(a);
    } else if (s < outerLength + turnLength) {
        const float b = (s - outerLength) / half;
        outside = radial(a1) * std::cos(b) + tangent(a1) * std::sin(b);
        point = radial(a1) * mid + outside * half;
        travel = -radial(a1) * std::sin(b) + tangent(a1) * std::cos(b);
    } else if (s < outerLength + turnLength + innerLength) {
        const float a = a1 - (s - outerLength - turnLength) / skateInner_;
        point = radial(a) * skateInner_;
        travel = -tangent(a);
        outside = -radial(a);
    } else {
        const float b = (s - outerLength - turnLength - innerLength) / half;
        outside = -radial(a0) * std::cos(b) - tangent(a0) * std::sin(b);
        point = radial(a0) * mid + outside * half;
        travel = radial(a0) * std::sin(b) - tangent(a0) * std::cos(b);
    }

    // Skating sways from one foot to the other: lean, and drift a little to that side
    const float sway = std::sin(2.0f * kPi * (time / skateStride_ + skater.phase));
    const glm::vec2 at = skateCentre_ + point + outside * (skater.lane + 0.25f * sway);

    // Models face +Z; map north is -Z in village space
    const float yaw = glm::degrees(std::atan2(travel.x, -travel.y));
    return glm::translate(glm::mat4(1.0f), mapToVillage(at.x, at.y, skateHeight_))
        * rotateY(yaw)
        * glm::rotate(glm::mat4(1.0f), glm::radians(skateSwayDeg_ * sway), glm::vec3(0.0f, 0.0f, 1.0f))
        * glm::scale(glm::mat4(1.0f), glm::vec3(skater.scale));
}

// Where a flyer (the sleigh, Santa or a reindeer) is at a given time
glm::mat4 ChristmasScene::flyerToVillage(const Flyer& flyer, float time) const {
    const float kTwoPi = 6.28318530718f;

    // Anticlockwise seen from above; flyers further ahead are further round the circle
    const float angle = glm::radians(flightStartDeg_ + flightDegPerSec_ * time)
        + flyer.ahead / flightRadius_;
    const glm::vec3 outward(std::cos(angle), 0.0f, -std::sin(angle));
    const glm::vec3 forward(-std::sin(angle), 0.0f, -std::cos(angle));

    const float bob = std::sin(kTwoPi * (time / bobPeriod_ + flyer.phase));
    const float height = flightHeight_
        + flightWave_ * std::sin(2.0f * angle)
        + flyer.gallop * bobHeight_ * bob;
    const glm::vec3 position = mapToVillage(flightCentre_.x, flightCentre_.y)
        + (outward * flightRadius_ + glm::vec3(0.0f, height, 0.0f)) * kCmPerMetre;

    // Models face +Z with +X on their left. Yaw to face along the path, roll into the
    // turn, then nod with the gallop; the offset rides along in that tilted frame.
    const float yaw = glm::degrees(std::atan2(forward.x, forward.z));
    const float pitch = flyer.gallop * bobPitchDeg_ * std::cos(kTwoPi * (time / bobPeriod_ + flyer.phase));
    return glm::translate(glm::mat4(1.0f), position)
        * rotateY(yaw)
        * glm::rotate(glm::mat4(1.0f), glm::radians(-flightBankDeg_), glm::vec3(0.0f, 0.0f, 1.0f))
        * glm::translate(glm::mat4(1.0f), glm::vec3(-flyer.offset.x, flyer.offset.y, flyer.offset.z) * kCmPerMetre)
        * glm::rotate(glm::mat4(1.0f), glm::radians(pitch), glm::vec3(1.0f, 0.0f, 0.0f))
        * glm::scale(glm::mat4(1.0f), glm::vec3(flyer.scale));
}

// Golden sparkles left behind the sleigh. Sparkle k was shed `age` seconds ago from
// wherever the back of the sleigh was then; since then it has drifted down, shrunk and
// faded, flickering as it goes.
void ChristmasScene::buildSleighTrail(const glm::mat4& villageToWorld, const glm::vec3& right,
                                      const glm::vec3& up, float time) {
    if (trailCount_ <= 0 || sleighFlyer_ < 0) return;
    const float worldPerMetre = glm::length(glm::vec3(villageToWorld[0])) * kCmPerMetre;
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
        addParticleTo(lightVertices_, glm::vec3(villageToWorld * glm::vec4(village, 1.0f)), size,
            glm::vec4(color, alpha), right, up);
    }
}

// Rebuilds moving_ for this moment in time
void ChristmasScene::updateMotion(float time) {
    const float kTwoPi = 6.28318530718f;
    moving_.clear();

    // --- Train ---
    const float travelled = trainSpeed_ * time;
    for (const TrainCar& car : trainCars_) {
        const glm::mat4 carToVillage = this->carToVillage(car, time);

        for (Mesh* mesh : car.body) {
            moving_.push_back({mesh, carToVillage, glm::mat4(1.0f), 0.0f, false, trainSelfLight_});
        }
        for (const TrainWheel& wheel : car.wheels) {
            // Rolling without slipping: the wheel turns through distance / radius
            const float angle = wheel.radius > 1e-3f ? std::fmod(travelled / wheel.radius, kTwoPi) : 0.0f;
            const glm::mat4 spin = glm::translate(glm::mat4(1.0f), wheel.centre)
                * glm::rotate(glm::mat4(1.0f), angle, glm::vec3(0.0f, 0.0f, 1.0f))
                * glm::translate(glm::mat4(1.0f), -wheel.centre);
            moving_.push_back({wheel.mesh, carToVillage, spin, 0.0f, false, trainSelfLight_});
        }
    }

    // --- Sleigh ---
    flyerTransforms_.clear();
    for (const Flyer& flyer : flyers_) {
        const glm::mat4 flyerToVillage = this->flyerToVillage(flyer, time);
        flyerTransforms_.push_back(flyerToVillage);
        for (Mesh& mesh : flyer.model->meshes()) {
            moving_.push_back({&mesh, flyerToVillage, glm::mat4(1.0f), 0.0f, false, sleighSelfLight_});
        }
    }

    // --- Skaters ---
    for (const Skater& skater : skaters_) {
        const glm::mat4 toVillage = skaterToVillage(skater, time);
        for (Mesh& mesh : skater.model->meshes()) {
            moving_.push_back({&mesh, toVillage, glm::mat4(1.0f)});
        }
    }

    // --- Big tree: glowing star, blinking bulbs ---
    const int colorCount = std::max(1, static_cast<int>(lightColors_.size()));
    for (size_t t = 0; t < bigTreeTransforms_.size(); ++t) {
        const glm::mat4& treeToVillage = bigTreeTransforms_[t];
        const float star = bigTreeStarBrightness_ * (1.0f + bigTreeStarPulse_ * std::sin(time * 2.0f));
        for (Mesh* mesh : bigTreeStar_) {
            moving_.push_back({mesh, treeToVillage, glm::mat4(1.0f), star});
        }
        for (Mesh& wire : bigTreeWires_) {
            moving_.push_back({&wire, treeToVillage, glm::mat4(1.0f)});
        }
        const float treeTime = time + 1.3f + 3.1f * static_cast<float>(t);
        const LightPattern pattern = lightPatterns_.empty() ? LightPattern::Steady
            : lightPatterns_[static_cast<size_t>(treeTime / lightPatternSeconds_) % lightPatterns_.size()];
        for (size_t i = 0; i < bigTreeBulbs_.size(); ++i) {
            // A bulb that is off is drawn as an ordinary unlit-looking object: emissive 0
            const float level = bulbLevel(pattern, static_cast<int>(i), colorCount, treeTime);
            moving_.push_back({&bigTreeBulbs_[i], treeToVillage, glm::mat4(1.0f),
                level * bigTreeBulbBrightness_, true});
        }
    }

    // --- Moon ---
    if (moonModel_) {
        const glm::mat4 moonToVillage = moonToVillage_ * rotateY(moonSpinDegPerSec_ * time);
        for (Mesh& mesh : moonModel_->meshes()) {
            moving_.push_back({&mesh, moonToVillage, glm::mat4(1.0f), moonBrightness_});
        }
    }
}

void ChristmasScene::setupAtmosphere(const YAML::Node& config) {
    // --- Moon ---
    if (config["moon"]) {
        const YAML::Node& moon = config["moon"];
        moonModel_ = getModelByPath(valueOr(moon, "path", std::string("3d_models/moon.obj")), "Moon");
        if (moonModel_) {
            const glm::vec2 at = vec2Or(moon, "at", glm::vec2(-18.0f, 24.0f));
            const glm::vec3 size = moonModel_->boundsMax() - moonModel_->boundsMin();
            const float modelDiameter = std::max(size.x, std::max(size.y, size.z));
            const float diameterCm = valueOr(moon, "diameter", 6.0f) * kCmPerMetre;
            moonToVillage_ = glm::translate(glm::mat4(1.0f), mapToVillage(at.x, at.y, valueOr(moon, "height", 30.0f)))
                * rotateY(valueOr(moon, "rot", 0.0f))
                * glm::scale(glm::mat4(1.0f), glm::vec3(modelDiameter > 0.0f ? diameterCm / modelDiameter : 1.0f));
            moonSpinDegPerSec_ = valueOr(moon, "spin_deg_per_sec", 0.0f);
            moonBrightness_ = valueOr(moon, "brightness", moonBrightness_);
        }
    }

    // --- Shooting star ---
    if (config["shooting_star"]) {
        const YAML::Node& star = config["shooting_star"];
        starEvery_ = valueOr(star, "every", 10.0f);
        starDuration_ = std::max(0.1f, valueOr(star, "duration", starDuration_));
        starHeight_ = vec2Or(star, "height", starHeight_);
        starRadius_ = valueOr(star, "radius", starRadius_);
        starTravel_ = valueOr(star, "travel", starTravel_);
        starSlopeDeg_ = vec2Or(star, "slope_deg", starSlopeDeg_);
        starTail_ = valueOr(star, "tail", starTail_);
        starSize_ = valueOr(star, "size", starSize_);
        starColor_ = vec3Or(star, "color", starColor_);
        starBrightness_ = valueOr(star, "brightness", starBrightness_);
    }

    // --- Particles (snow and smoke) ---
    const YAML::Node snow = config["snow"];
    const int flakes = snow ? valueOr(snow, "count", 1400) : 0;
    if (flakes > 0) {
        snowCentre_ = vec2Or(snow, "centre", snowCentre_);
        snowTop_ = valueOr(snow, "top", snowTop_);
        snowSway_ = valueOr(snow, "sway", snowSway_);
        snowOpacity_ = valueOr(snow, "opacity", snowOpacity_);
        snowColor_ = vec3Or(snow, "color", snowColor_);
        const float radius = valueOr(snow, "radius", 30.0f);
        const float speed = valueOr(snow, "fall_speed", 2.2f);
        const float size = valueOr(snow, "size", 0.16f);

        // A fixed, repeatable scatter: the same flakes every run
        unsigned int seed = 20261201u;
        auto random01 = [&seed]() {
            seed = seed * 1664525u + 1013904223u;
            return static_cast<float>(seed >> 8) / 16777216.0f;
        };
        snowflakes_.reserve(flakes);
        for (int i = 0; i < flakes; ++i) {
            // Square root spreads the flakes evenly over the disc rather than bunching at the centre
            const float r = radius * std::sqrt(random01());
            const float a = 6.28318530718f * random01();
            Snowflake flake;
            flake.at = glm::vec2(r * std::cos(a), r * std::sin(a));
            flake.startHeight = random01();
            flake.speed = speed * (0.7f + 0.6f * random01());
            flake.size = size * (0.6f + 0.8f * random01());
            flake.phase = 6.28318530718f * random01();
            snowflakes_.push_back(flake);
        }
    }
    if (!snowflakes_.empty() || smokeEnabled_ || !litTrees_.empty() || sleighLights_ || trailCount_ > 0 || trainLights_ || starEvery_ > 0.0f) {
        particleShader_ = std::make_unique<Shader>("shaders/particle.vs", "shaders/particle.fs");
        glGenVertexArrays(1, &particleVao_);
        glGenBuffers(1, &particleVbo_);
        glBindVertexArray(particleVao_);
        glBindBuffer(GL_ARRAY_BUFFER, particleVbo_);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(ParticleVertex), (void*)offsetof(ParticleVertex, position));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(ParticleVertex), (void*)offsetof(ParticleVertex, uv));
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(ParticleVertex), (void*)offsetof(ParticleVertex, color));
        glBindVertexArray(0);
    }

    // --- Aurora ---
    if (config["aurora"] && valueOr(config["aurora"], "strength", 0.0f) > 0.0f) {
        const YAML::Node& aurora = config["aurora"];
        auroraStrength_ = valueOr(aurora, "strength", auroraStrength_);
        auroraCentre_ = vec2Or(aurora, "centre", auroraCentre_);
        auroraLowColor_ = vec3Or(aurora, "low_color", auroraLowColor_);
        auroraHighColor_ = vec3Or(aurora, "high_color", auroraHighColor_);
        if (aurora["ribbons"]) {
            float phase = 0.0f;
            for (const auto& item : aurora["ribbons"]) {
                auroraRibbons_.push_back({valueOr(item, "radius", 27.0f), valueOr(item, "start_deg", 20.0f),
                    valueOr(item, "end_deg", 160.0f), valueOr(item, "base_height", 20.0f),
                    valueOr(item, "height", 12.0f), phase});
                phase += 2.1f;
            }
        }
        auroraShader_ = std::make_unique<Shader>("shaders/aurora.vs", "shaders/aurora.fs");

        // A grid of (u, v) points as triangles; the vertex shader bends it into a curtain
        const int kColumns = 160;
        const int kRows = 6;
        std::vector<glm::vec2> grid;
        for (int col = 0; col < kColumns; ++col) {
            for (int row = 0; row < kRows; ++row) {
                const float u0 = static_cast<float>(col) / kColumns, u1 = static_cast<float>(col + 1) / kColumns;
                const float v0 = static_cast<float>(row) / kRows, v1 = static_cast<float>(row + 1) / kRows;
                grid.insert(grid.end(), {{u0, v0}, {u1, v0}, {u1, v1}, {u0, v0}, {u1, v1}, {u0, v1}});
            }
        }
        auroraVertexCount_ = static_cast<int>(grid.size());
        glGenVertexArrays(1, &auroraVao_);
        glGenBuffers(1, &auroraVbo_);
        glBindVertexArray(auroraVao_);
        glBindBuffer(GL_ARRAY_BUFFER, auroraVbo_);
        glBufferData(GL_ARRAY_BUFFER, grid.size() * sizeof(glm::vec2), grid.data(), GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(glm::vec2), (void*)0);
        glBindVertexArray(0);
    }
}

void ChristmasScene::addParticle(const glm::vec3& worldPos, float worldSize, const glm::vec4& color,
                                 const glm::vec3& right, const glm::vec3& up) {
    addParticleTo(particleVertices_, worldPos, worldSize, color, right, up);
}

void ChristmasScene::addParticleTo(std::vector<ParticleVertex>& out, const glm::vec3& worldPos, float worldSize,
                                   const glm::vec4& color, const glm::vec3& right, const glm::vec3& up) {
    const glm::vec3 r = right * (worldSize * 0.5f);
    const glm::vec3 u = up * (worldSize * 0.5f);
    const ParticleVertex corners[4] = {
        {worldPos - r - u, {-1.0f, -1.0f}, color},
        {worldPos + r - u, {1.0f, -1.0f}, color},
        {worldPos + r + u, {1.0f, 1.0f}, color},
        {worldPos - r + u, {-1.0f, 1.0f}, color},
    };
    for (int index : {0, 1, 2, 0, 2, 3}) {
        out.push_back(corners[index]);
    }
}

// One shooting star per `starEvery_` seconds, the first after one full wait. Where it
// starts, which way it goes and how steeply it falls are picked afresh for each one.
void ChristmasScene::buildShootingStar(const glm::mat4& villageToWorld, const glm::vec3& right,
                                       const glm::vec3& up, float time) {
    if (starEvery_ <= 0.0f) return;
    const unsigned int number = static_cast<unsigned int>(time / starEvery_);
    const float age = time - static_cast<float>(number) * starEvery_;
    // The tail needs a moment to finish crossing after the head has gone
    const float tailTime = starDuration_ * starTail_ / std::max(starTravel_, 0.01f);
    if (number == 0 || age > starDuration_ + tailTime) return;

    const float kTwoPi = 6.28318530718f;
    const float worldPerMetre = glm::length(glm::vec3(villageToWorld[0])) * kCmPerMetre;

    // Start somewhere over the village; head off in any compass direction, falling as it goes
    const float startAngle = kTwoPi * hash01(number, 11u);
    const float startRadius = starRadius_ * std::sqrt(hash01(number, 12u));
    const glm::vec3 start(startRadius * std::cos(startAngle),
                          glm::mix(starHeight_.x, starHeight_.y, hash01(number, 13u)),
                          startRadius * std::sin(startAngle));
    const float heading = kTwoPi * hash01(number, 14u);
    const float slope = glm::radians(glm::mix(starSlopeDeg_.x, starSlopeDeg_.y, hash01(number, 15u)));
    const glm::vec3 direction(std::cos(heading) * std::cos(slope), -std::sin(slope), std::sin(heading) * std::cos(slope));

    // The head, then the tail behind it: smaller and fainter the further back
    const int kPieces = 36;
    for (int i = 0; i < kPieces; ++i) {
        const float back = static_cast<float>(i) / (kPieces - 1);   // 0 at the head, 1 at the tip of the tail
        const float travelled = starTravel_ * age / starDuration_ - starTail_ * back;
        if (travelled < 0.0f || travelled > starTravel_) continue;  // not out yet, or already burnt out
        const float along = travelled / starTravel_;
        // Flares up quickly, burns out towards the end of its path
        const float glow = glm::smoothstep(0.0f, 0.12f, along) * (1.0f - glm::smoothstep(0.7f, 1.0f, along));
        const float alpha = glow * (1.0f - back) * (1.0f - back);
        if (alpha < 0.01f) continue;
        const glm::vec3 metres = start + direction * travelled;
        if (!insideGlobe(metres.x, -metres.z, metres.y, 1.0f)) continue;   // it burns out at the glass
        const glm::vec3 village = metres * kCmPerMetre;
        const glm::vec3 color = glm::mix(glm::vec3(1.0f), starColor_, glm::smoothstep(0.0f, 0.15f, back)) * starBrightness_;
        addParticleTo(lightVertices_, glm::vec3(villageToWorld * glm::vec4(village, 1.0f)),
            starSize_ * (1.0f - 0.8f * back) * worldPerMetre, glm::vec4(color, alpha), right, up);
    }
}

// Expects particleShader_ in use with blending set up
void ChristmasScene::drawParticles(const std::vector<ParticleVertex>& vertices, float softness) {
    if (vertices.empty()) return;
    particleShader_->setFloat("softness", softness);
    glBindVertexArray(particleVao_);
    glBindBuffer(GL_ARRAY_BUFFER, particleVbo_);
    glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(ParticleVertex), vertices.data(), GL_STREAM_DRAW);
    glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(vertices.size()));
    glBindVertexArray(0);
}

// Draws and empties particleVertices_
void ChristmasScene::flushParticles(float softness) {
    drawParticles(particleVertices_, softness);
    particleVertices_.clear();
}

// Builds the glass (a sphere cut off at the ground) and adds the base under the village
void ChristmasScene::setupGlobe(const YAML::Node& globe) {
    globe_ = valueOr(globe, "enabled", true);
    if (!globe_) return;
    const float radius = valueOr(globe, "radius", 37.0f) * kCmPerMetre;
    const float groundRadius = std::min(valueOr(globe, "ground_radius", 30.6f) * kCmPerMetre, radius);
    globeTint_ = vec3Or(globe, "tint", globeTint_);
    globeOpacity_ = valueOr(globe, "opacity", globeOpacity_);
    globeRim_ = valueOr(globe, "rim", globeRim_);
    globeHighlight_ = valueOr(globe, "highlight", globeHighlight_);

    // The base hangs below the snow; lift everything so it stands on the table instead
    globeLift_ = valueOr(globe, "base_height", 0.0f);
    const std::string baseName = valueOr(globe, "base_model", std::string());
    if (!baseName.empty()) {
        if (Model* base = getModel(baseName)) {
            instances_.push_back({base, glm::mat4(1.0f)});
        }
    }

    // The sphere's centre is above the ground by just enough for it to meet the ground
    // in a circle of groundRadius. Rings run from the top of the sphere down to there.
    const float centreHeight = std::sqrt(radius * radius - groundRadius * groundRadius);
    globeRadius_ = radius / kCmPerMetre;
    globeCentreHeight_ = centreHeight / kCmPerMetre;
    const float lowest = std::acos(-centreHeight / radius);     // angle from straight up
    const int kRings = 40;
    const int kSegments = 96;
    auto point = [&](int ring, int segment) {
        const float down = lowest * static_cast<float>(ring) / kRings;
        const float round = 6.28318530718f * static_cast<float>(segment) / kSegments;
        return glm::vec3(std::sin(down) * std::cos(round), std::cos(down), std::sin(down) * std::sin(round));
    };
    std::vector<glm::vec3> data;    // position, normal, position, normal...
    auto push = [&](const glm::vec3& outward) {
        data.push_back(glm::vec3(0.0f, centreHeight, 0.0f) + outward * radius);
        data.push_back(outward);
    };
    for (int ring = 0; ring < kRings; ++ring) {
        for (int segment = 0; segment < kSegments; ++segment) {
            const glm::vec3 a = point(ring, segment), b = point(ring + 1, segment);
            const glm::vec3 c2 = point(ring + 1, segment + 1), d = point(ring, segment + 1);
            push(a); push(b); push(c2);
            push(a); push(c2); push(d);
        }
    }
    globeVertexCount_ = static_cast<int>(data.size() / 2);
    glGenVertexArrays(1, &globeVao_);
    glGenBuffers(1, &globeVbo_);
    glBindVertexArray(globeVao_);
    glBindBuffer(GL_ARRAY_BUFFER, globeVbo_);
    glBufferData(GL_ARRAY_BUFFER, data.size() * sizeof(glm::vec3), data.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 2 * sizeof(glm::vec3), (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 2 * sizeof(glm::vec3), (void*)sizeof(glm::vec3));
    glBindVertexArray(0);

    globeShader_ = std::make_unique<Shader>("shaders/globe.vs", "shaders/globe.fs");
}

bool ChristmasScene::insideGlobe(float x, float y, float height, float margin) const {
    if (!globe_) return true;
    const float reach = globeRadius_ - margin;
    const float up = height - globeCentreHeight_;
    return x * x + y * y + up * up < reach * reach;
}

// The glass goes on last, over everything inside it. It is tested against the village's
// depth, so the far wall is hidden behind buildings, but writes none of its own.
void ChristmasScene::drawGlobe(const glm::mat4& view, const glm::mat4& projection, const glm::mat4& villageToWorld) {
    if (!globe_ || !globeShader_) return;
    const glm::mat3 rotation(villageToWorld);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);    // both the near and the far wall
    globeShader_->use();
    globeShader_->setMat4("model", villageToWorld);
    globeShader_->setMat4("view", view);
    globeShader_->setMat4("projection", projection);
    globeShader_->setVec3("cameraPos", glm::vec3(glm::inverse(view)[3]));
    globeShader_->setVec3("tint", globeTint_);
    globeShader_->setFloat("opacity", globeOpacity_);
    globeShader_->setFloat("rim", globeRim_);
    globeShader_->setFloat("highlight", globeHighlight_);
    // Two pretend room lights, fixed to the village so the reflections stay put on the glass
    globeShader_->setVec3("lightA", glm::normalize(rotation * glm::vec3(-0.55f, 0.75f, 0.55f)));
    globeShader_->setVec3("lightB", glm::normalize(rotation * glm::vec3(0.7f, 0.5f, 0.35f)));
    glBindVertexArray(globeVao_);
    glDrawArrays(GL_TRIANGLES, 0, globeVertexCount_);
    glBindVertexArray(0);
    glEnable(GL_CULL_FACE);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
}

// Every placed lamp post becomes a small light at the height of its lantern
void ChristmasScene::setupLampLight(const YAML::Node& lamps) {
    const int kMaxLamps = 32;   // MAX_LAMPS in the village shader
    const float height = valueOr(lamps, "height", 3.3f) * kCmPerMetre;
    lampLightRadius_ = valueOr(lamps, "radius", lampLightRadius_);
    lampLightColor_ = vec3Or(lamps, "color", glm::vec3(1.0f, 0.78f, 0.45f)) * valueOr(lamps, "strength", 0.9f);

    std::set<Model*> models;
    if (lamps["models"]) {
        for (const auto& item : lamps["models"]) {
            if (Model* model = getModel(item.as<std::string>())) models.insert(model);
        }
    }
    for (const Instance& instance : instances_) {
        if (!models.count(instance.model)) continue;
        if (static_cast<int>(lampPositions_.size()) >= kMaxLamps) {
            std::cout << "Christmas scene: more than " << kMaxLamps << " lamp posts; the extra ones glow but cast no light" << std::endl;
            break;
        }
        lampPositions_.push_back(glm::vec3(instance.transform * glm::vec4(0.0f, height, 0.0f, 1.0f)));
    }
}

// Winds a string of bulbs round every placed tree of the listed models
void ChristmasScene::setupTreeLights(const YAML::Node& lights) {
    const float kTwoPi = 6.28318530718f;
    const float spacing = std::max(1.0f, valueOr(lights, "spacing", 0.45f) * kCmPerMetre);
    const float turnsPerMetre = valueOr(lights, "turns_per_metre", 0.9f);
    const float from = valueOr(lights, "from", 0.22f);
    const float to = valueOr(lights, "to", 0.93f);
    const float standOff = valueOr(lights, "stand_off", 0.04f) * kCmPerMetre;
    lightSize_ = valueOr(lights, "size", lightSize_);
    lightBrightness_ = valueOr(lights, "brightness", lightBrightness_);
    lightPatternSeconds_ = std::max(0.5f, valueOr(lights, "pattern_seconds", lightPatternSeconds_));

    if (lights["colors"]) {
        for (const auto& item : lights["colors"]) {
            const auto rgb = item.as<std::vector<float>>();
            if (rgb.size() == 3) lightColors_.push_back(glm::vec3(rgb[0], rgb[1], rgb[2]));
        }
    }
    if (lightColors_.empty()) {
        lightColors_ = {{1.0f, 0.20f, 0.15f}, {1.0f, 0.75f, 0.20f}, {0.20f, 0.90f, 0.35f}, {0.25f, 0.55f, 1.0f}};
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
                lightPatterns_.push_back(found->second);
            } else {
                std::cout << "Christmas scene: unknown light pattern '" << item.as<std::string>() << "'" << std::endl;
            }
        }
    }
    if (lightPatterns_.empty()) lightPatterns_ = {LightPattern::Steady};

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

    std::set<Model*> models;
    if (lights["models"]) {
        for (const auto& item : lights["models"]) {
            Model* model = getModel(item.as<std::string>());
            if (!model || bulbsByModel_.count(model)) continue;
            models.insert(model);

            // Walk a spiral up the tree in small steps, dropping a bulb every `spacing`
            // along the way
            const float bottom = model->boundsMin().y;
            const float height = model->boundsMax().y - bottom;
            const float turns = turnsPerMetre * (to - from) * height / kCmPerMetre;
            const int kSteps = 800;
            std::vector<Bulb>& bulbs = bulbsByModel_[model];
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
                    bulbs.push_back({point});
                    sinceBulb = 0.0f;
                }
            }
        }
    }

    for (const Instance& instance : instances_) {
        auto found = bulbsByModel_.find(instance.model);
        if (found == bulbsByModel_.end() || found->second.empty()) continue;
        // Start each tree somewhere different in the cycle of patterns
        const float offset = static_cast<float>(litTrees_.size()) * 2.7f;
        litTrees_.push_back({&found->second, instance.transform, offset});
    }
    size_t bulbCount = 0;
    for (const LitTree& tree : litTrees_) bulbCount += tree.bulbs->size();
    std::cout << "Christmas scene: " << bulbCount << " lights on " << litTrees_.size() << " trees." << std::endl;
}

// Finds the star and the string of lights in the big tree's model by part name, and
// breaks the string up into its separate bulbs
void ChristmasScene::setupBigTree(const YAML::Node& tree) {
    Model* model = getModel(valueOr(tree, "model", std::string("christmas_tree")));
    if (!model) return;
    const std::string starName = valueOr(tree, "star", std::string("Star"));
    const std::string lightsName = valueOr(tree, "lights", std::string("Lights"));
    bigTreeBulbBrightness_ = valueOr(tree, "brightness", bigTreeBulbBrightness_);
    bigTreeStarBrightness_ = valueOr(tree, "star_brightness", bigTreeStarBrightness_);
    bigTreeStarPulse_ = valueOr(tree, "star_pulse", bigTreeStarPulse_);

    for (const Instance& instance : instances_) {
        if (instance.model == model) bigTreeTransforms_.push_back(instance.transform);
    }
    if (bigTreeTransforms_.empty()) return;

    struct Piece { std::vector<Vertex> vertices; std::vector<unsigned int> indices; float height = 0.0f; };
    std::vector<Piece> bulbs;
    for (Mesh& mesh : model->meshes()) {
        const std::string& name = mesh.nodeName_.empty() ? mesh.meshName_ : mesh.nodeName_;
        if (!starName.empty() && name.find(starName) != std::string::npos) {
            hiddenMeshes_.insert(&mesh);
            bigTreeStar_.push_back(&mesh);
            continue;
        }
        if (lightsName.empty() || name.find(lightsName) == std::string::npos) continue;
        hiddenMeshes_.insert(&mesh);

        // Triangles that share a corner belong to the same piece. Corners are matched by
        // position, because the file repeats a vertex wherever its normal or UV differs.
        std::map<std::tuple<int, int, int>, int> byPosition;
        std::vector<int> corner(mesh.vertices_.size());
        std::vector<int> parent;
        for (size_t i = 0; i < mesh.vertices_.size(); ++i) {
            const glm::vec3& p = mesh.vertices_[i].position;
            const auto key = std::make_tuple(static_cast<int>(std::lround(p.x * 100.0f)),
                static_cast<int>(std::lround(p.y * 100.0f)), static_cast<int>(std::lround(p.z * 100.0f)));
            auto inserted = byPosition.emplace(key, static_cast<int>(parent.size()));
            if (inserted.second) parent.push_back(static_cast<int>(parent.size()));
            corner[i] = inserted.first->second;
        }
        auto root = [&parent](int a) {
            while (parent[a] != a) {
                parent[a] = parent[parent[a]];
                a = parent[a];
            }
            return a;
        };
        for (size_t i = 0; i + 2 < mesh.indices_.size(); i += 3) {
            const int a = root(corner[mesh.indices_[i]]);
            for (int k = 1; k < 3; ++k) {
                const int b = root(corner[mesh.indices_[i + k]]);
                if (a != b) parent[b] = a;
            }
        }

        // Gather each piece's triangles into a mesh of its own
        std::map<int, Piece> pieces;
        std::map<int, std::map<unsigned int, unsigned int>> remap;
        for (size_t i = 0; i < mesh.indices_.size(); ++i) {
            const unsigned int index = mesh.indices_[i];
            const int id = root(corner[index]);
            Piece& piece = pieces[id];
            auto inserted = remap[id].emplace(index, static_cast<unsigned int>(piece.vertices.size()));
            if (inserted.second) piece.vertices.push_back(mesh.vertices_[index]);
            piece.indices.push_back(inserted.first->second);
        }

        // The bulbs are all the same size; anything much bigger is the wire they hang on
        std::vector<size_t> sizes;
        for (const auto& entry : pieces) sizes.push_back(entry.second.indices.size());
        std::sort(sizes.begin(), sizes.end());
        const size_t typical = sizes.empty() ? 0 : sizes[sizes.size() / 2];
        for (auto& entry : pieces) {
            Piece& piece = entry.second;
            if (piece.indices.size() > typical * 3) {
                bigTreeWires_.emplace_back(piece.vertices, piece.indices, mesh.textures_, name + "_wire");
                continue;
            }
            for (const Vertex& v : piece.vertices) piece.height += v.position.y;
            piece.height /= static_cast<float>(piece.vertices.size());
            bulbs.push_back(std::move(piece));
        }
        // All bulb meshes share the string's texture
        std::sort(bulbs.begin(), bulbs.end(), [](const Piece& a, const Piece& b) { return a.height < b.height; });
        for (const Piece& piece : bulbs) {
            bigTreeBulbs_.emplace_back(piece.vertices, piece.indices, mesh.textures_, name + "_bulb");
        }
        bulbs.clear();
    }
    std::cout << "Christmas scene: big tree has " << bigTreeBulbs_.size() << " bulbs and "
              << bigTreeStar_.size() << " star part(s)." << std::endl;
}

// How bright one bulb is (0 to 1) under a pattern at a moment in time
float ChristmasScene::bulbLevel(LightPattern pattern, int bulb, int colorCount, float time) {
    const float kTwoPi = 6.28318530718f;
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

// Adds this frame's tree bulbs to lightVertices_ as camera-facing dots
void ChristmasScene::buildTreeLights(const glm::mat4& villageToWorld, const glm::vec3& right,
                                     const glm::vec3& up, float time) {
    const float worldSize = lightSize_ * glm::length(glm::vec3(villageToWorld[0])) * kCmPerMetre;
    const int colorCount = static_cast<int>(lightColors_.size());
    const int patternCount = static_cast<int>(lightPatterns_.size());

    for (const LitTree& tree : litTrees_) {
        const float treeTime = time + tree.timeOffset;
        const LightPattern pattern = lightPatterns_[static_cast<int>(treeTime / lightPatternSeconds_) % patternCount];
        const glm::mat4 toWorld = villageToWorld * tree.transform;
        for (size_t i = 0; i < tree.bulbs->size(); ++i) {
            const int bulb = static_cast<int>(i);
            const float level = bulbLevel(pattern, bulb, colorCount, treeTime);
            if (level < 0.02f) continue;    // off
            const glm::vec3 world = glm::vec3(toWorld * glm::vec4((*tree.bulbs)[i].position, 1.0f));
            addParticleTo(lightVertices_, world, worldSize,
                glm::vec4(lightColors_[bulb % colorCount] * lightBrightness_, level), right, up);
        }
    }
}

// The see-through things. They are tested against the solid village's depth, so buildings
// hide what is behind them, but they don't write depth themselves, so they never hide
// each other.
void ChristmasScene::drawAtmosphere(const glm::mat4& view, const glm::mat4& projection,
                                    const glm::mat4& villageToWorld, float time) {
    const bool haveParticles = particleShader_
        && (!snowflakes_.empty() || smokeEnabled_ || !litTrees_.empty() || sleighLights_ || trailCount_ > 0 || trainLights_ || starEvery_ > 0.0f);
    lastView_ = view;
    lastProjection_ = projection;
    if (!auroraShader_ && !haveParticles) return;

    glEnable(GL_BLEND);
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);    // curtains and dots are seen from both sides

    // --- Aurora: light adds to whatever is behind it ---
    if (auroraShader_) {
        glBlendFunc(GL_ONE, GL_ONE);
        auroraShader_->use();
        auroraShader_->setMat4("model", villageToWorld);
        auroraShader_->setMat4("view", view);
        auroraShader_->setMat4("projection", projection);
        auroraShader_->setFloat("time", time);
        auroraShader_->setFloat("strength", auroraStrength_);
        auroraShader_->setVec3("lowColor", auroraLowColor_);
        auroraShader_->setVec3("highColor", auroraHighColor_);
        const glm::vec3 centre = mapToVillage(auroraCentre_.x, auroraCentre_.y);
        auroraShader_->setVec2("centre", centre.x, centre.z);
        glBindVertexArray(auroraVao_);
        for (const AuroraRibbon& ribbon : auroraRibbons_) {
            auroraShader_->setFloat("phase", ribbon.phase);
            auroraShader_->setFloat("radius", ribbon.radius * kCmPerMetre);
            auroraShader_->setVec2("angles", glm::radians(ribbon.startDeg), glm::radians(ribbon.endDeg));
            auroraShader_->setFloat("baseHeight", ribbon.baseHeight * kCmPerMetre);
            auroraShader_->setFloat("height", ribbon.height * kCmPerMetre);
            glDrawArrays(GL_TRIANGLES, 0, auroraVertexCount_);
        }
        glBindVertexArray(0);
    }

    if (haveParticles) {
        // Dots face the camera: build them from the camera's own right and up directions
        const glm::mat4 cameraToWorld = glm::inverse(view);
        const glm::vec3 right = glm::normalize(glm::vec3(cameraToWorld[0]));
        const glm::vec3 up = glm::normalize(glm::vec3(cameraToWorld[1]));
        const float worldPerMetre = glm::length(glm::vec3(villageToWorld[0])) * kCmPerMetre;
        auto toWorld = [&villageToWorld](const glm::vec3& village) {
            return glm::vec3(villageToWorld * glm::vec4(village, 1.0f));
        };

        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        particleShader_->use();
        particleShader_->setMat4("view", view);
        particleShader_->setMat4("projection", projection);

        // --- Lights: tree bulbs, sleigh lamps and the bulbs on its ropes ---
        // Kept in lightVertices_ so the bloom pass can draw them again for their halo
        lightVertices_.clear();
        if (!litTrees_.empty()) {
            buildTreeLights(villageToWorld, right, up, time);
        }
        buildSleighLights(villageToWorld, right, up, glm::vec3(cameraToWorld[3]), time);
        buildSleighTrail(villageToWorld, right, up, time);
        buildTrainLights(villageToWorld, right, up, time);
        buildShootingStar(villageToWorld, right, up, time);
        flushParticles(0.02f);      // the ropes: hard-edged strips
        drawParticles(lightVertices_, 0.5f);

        // --- Smoke ---
        // Puff k left the chimney `age` seconds ago, from wherever the chimney was then,
        // and has been rising and spreading since.
        if (smokeEnabled_ && smokeCar_ >= 0 && smokeCar_ < static_cast<int>(trainCars_.size())) {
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

                const glm::vec3 chimney = glm::vec3(carToVillage(trainCars_[smokeCar_], born) * glm::vec4(chimney_, 1.0f));
                const glm::vec3 village = chimney
                    + (glm::vec3(0.0f, smokeRise_ * age * (1.0f - 0.35f * life), 0.0f) + drift * age) * kCmPerMetre;
                const glm::vec3 world = toWorld(village);
                const float size = glm::mix(smokeSize_.x, smokeSize_.y, std::sqrt(life)) * worldPerMetre;
                const float alpha = smokeOpacity_ * (1.0f - life) * glm::smoothstep(0.0f, 0.08f, life);
                puffs.push_back({world, size, alpha, (view * glm::vec4(world, 1.0f)).z});
            }
            // Furthest first, so nearer puffs blend over the ones behind
            std::sort(puffs.begin(), puffs.end(), [](const Puff& a, const Puff& b) { return a.depth < b.depth; });
            for (const Puff& puff : puffs) {
                addParticle(puff.world, puff.size, glm::vec4(smokeColor_, puff.alpha), right, up);
            }
            flushParticles(0.9f);
        }

        // --- Snow ---
        for (const Snowflake& flake : snowflakes_) {
            const float fallen = std::fmod(flake.startHeight + flake.speed * time / snowTop_, 1.0f);
            const float height = snowTop_ * (1.0f - fallen);
            const glm::vec2 sway(std::sin(time * 0.9f + flake.phase), std::cos(time * 0.7f + flake.phase * 1.3f));
            const glm::vec2 at = snowCentre_ + flake.at + sway * snowSway_;
            if (!insideGlobe(at.x, at.y, height)) continue;     // no snow outside the glass
            // Fade in at the top and out just above the ground rather than popping
            const float fade = glm::smoothstep(0.0f, 0.08f, fallen) * (1.0f - glm::smoothstep(0.96f, 1.0f, fallen));
            addParticle(toWorld(mapToVillage(at.x, at.y, height)), flake.size * worldPerMetre,
                glm::vec4(snowColor_, snowOpacity_ * fade), right, up);
        }
        flushParticles(0.6f);
    }

    glEnable(GL_CULL_FACE);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
}

void ChristmasScene::render(const FrameContext& frame) {
    updateMotion(frame.elapsedTime);

    glm::mat4 view = frame.view;
    glm::mat4 projection = frame.projection;
    glm::mat4 villageToWorld;

    if (markerTracker_ && frame.cameraFrame) {
        // On the marker: the world is marker space, seen through the real camera's lens.
        // Nothing is drawn while the marker is out of view.
        if (!markerTracker_->update(*frame.cameraFrame, frame.deltaTime)) {
            return;
        }
        view = markerTracker_->view();
        projection = markerTracker_->projection(0.02f, 50.0f);
        villageToWorld = villageToMarker_;
    } else {
        // Following the hand (or no webcam): scale down, spin, tip towards the camera,
        // move to the anchor
        spinDeg_ = std::fmod(spinDeg_ + spinDegPerSec_ * frame.deltaTime, 360.0f);
        villageToWorld = glm::translate(glm::mat4(1.0f), frame.anchorPos)
            * glm::rotate(glm::mat4(1.0f), glm::radians(tiltDeg_), glm::vec3(1.0f, 0.0f, 0.0f))
            * rotateY(spinDeg_)
            * glm::scale(glm::mat4(1.0f), glm::vec3(unitsPerMetre_ / kCmPerMetre));
    }

    // In a snow globe the village stands on the globe's base
    if (globe_ && globeLift_ != 0.0f) {
        villageToWorld = villageToWorld * glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, globeLift_ * kCmPerMetre, 0.0f));
    }

    // Directions don't care about the translation or the (uniform) scale
    const glm::mat3 villageRotation(villageToWorld);

    shader_->use();
    shader_->setMat4("view", view);
    shader_->setMat4("projection", projection);
    shader_->setVec3("lightDir", glm::normalize(villageRotation * lightDirection_));
    shader_->setVec3("upDir", glm::normalize(villageRotation * kUp));
    shader_->setVec3("lightColor", lightColor_);
    shader_->setVec3("skyColor", skyColor_);
    shader_->setVec3("groundColor", groundColor_);

    // Lamp posts, in world space like the rest of the lighting
    shader_->setInt("lampCount", static_cast<int>(lampPositions_.size()));
    shader_->setVec3("lampColor", lampLightColor_);
    shader_->setFloat("lampRadius", lampLightRadius_ * kCmPerMetre * glm::length(glm::vec3(villageToWorld[0])));
    for (size_t i = 0; i < lampPositions_.size(); ++i) {
        shader_->setVec3("lampPos[" + std::to_string(i) + "]",
            glm::vec3(villageToWorld * glm::vec4(lampPositions_[i], 1.0f)));
    }

    drawInstances(villageToWorld, Pass::Colour);
    drawAtmosphere(view, projection, villageToWorld, frame.elapsedTime);
    if (bloomStrength_ > 0.0f) {
        // drawAtmosphere switched shaders; the bloom pass draws the village again
        shader_->use();
        renderBloom(villageToWorld);
    }
    drawGlobe(view, projection, villageToWorld);
}

// Parts that give off light are separate meshes named "<asset>_glow"
bool ChristmasScene::isGlowMesh(const Mesh& mesh) {
    auto endsWithGlow = [](const std::string& name) {
        static const std::string suffix = "_glow";
        return name.size() >= suffix.size()
            && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    return endsWithGlow(mesh.meshName_) || endsWithGlow(mesh.nodeName_);
}

// Expects shader_ to be in use with the view, projection and lighting already set.
// Pass::GlowOnly draws everything else black, so solid objects still hide the glow behind them.
void ChristmasScene::drawInstances(const glm::mat4& villageToWorld, Pass pass) {
    const float litForSolid = pass == Pass::Colour ? 1.0f : 0.0f;
    shader_->setVec3("selfLight", glm::vec3(0.0f));
    for (const Instance& instance : instances_) {
        shader_->setMat4("model", villageToWorld * instance.transform);
        for (Mesh& mesh : instance.model->meshes()) {
            if (!hiddenMeshes_.empty() && hiddenMeshes_.count(&mesh)) continue;
            const bool glow = isGlowMesh(mesh);
            shader_->setFloat("lit", glow ? 0.0f : litForSolid);
            shader_->setFloat("emissive", glow ? glowBrightness_ : 0.0f);
            mesh.draw(*shader_);
        }
    }
    for (const DrawItem& item : moving_) {
        const float emissive = item.emissive > 0.0f ? item.emissive
            : (isGlowMesh(*item.mesh) ? glowBrightness_ : 0.0f);
        shader_->setMat4("model", villageToWorld * item.model);
        shader_->setFloat("lit", (emissive > 0.0f && !item.alsoLit) ? 0.0f : litForSolid);
        shader_->setFloat("emissive", emissive);
        shader_->setVec3("selfLight", item.selfLight);
        item.mesh->draw(*shader_, item.meshModel);
    }
}

void ChristmasScene::resizeBloomTargets(int width, int height) {
    if (width == bloomWidth_ && height == bloomHeight_) return;
    bloomWidth_ = width;
    bloomHeight_ = height;

    if (!bloomFbo_[0]) {
        glGenFramebuffers(2, bloomFbo_);
        glGenTextures(2, bloomTex_);
        glGenRenderbuffers(1, &bloomDepth_);
    }
    glBindRenderbuffer(GL_RENDERBUFFER, bloomDepth_);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width, height);
    glBindRenderbuffer(GL_RENDERBUFFER, 0);

    for (int i = 0; i < 2; ++i) {
        glBindTexture(GL_TEXTURE_2D, bloomTex_[i]);
        // Floating point, so glow brighter than 1 survives until it is added to the screen
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB16F, width, height, 0, GL_RGB, GL_FLOAT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        glBindFramebuffer(GL_FRAMEBUFFER, bloomFbo_[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, bloomTex_[i], 0);
        if (i == 0) {
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, bloomDepth_);
        }
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            std::cout << "Christmas scene: bloom framebuffer " << i << " is incomplete; halo disabled" << std::endl;
            bloomStrength_ = 0.0f;
        }
    }
    glBindTexture(GL_TEXTURE_2D, 0);
}

// Halo around the glowing parts: draw them alone into a small off-screen image, blur it,
// and add the result over the frame. Expects shader_ in use, as left by render().
void ChristmasScene::renderBloom(const glm::mat4& villageToWorld) {
    GLint viewport[4];
    GLint screenFbo = 0;
    glGetIntegerv(GL_VIEWPORT, viewport);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &screenFbo);

    const int kDownscale = 4;
    resizeBloomTargets(std::max(1, viewport[2] / kDownscale), std::max(1, viewport[3] / kDownscale));
    if (bloomStrength_ <= 0.0f) {
        glBindFramebuffer(GL_FRAMEBUFFER, screenFbo);
        return;
    }

    // 1. Glowing parts only, hidden where something solid is in front
    glBindFramebuffer(GL_FRAMEBUFFER, bloomFbo_[0]);
    glViewport(0, 0, bloomWidth_, bloomHeight_);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    drawInstances(villageToWorld, Pass::GlowOnly);

    // The tree lights are dots rather than meshes; add them so they get a halo too
    if (!lightVertices_.empty() && particleShader_) {
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glDepthMask(GL_FALSE);
        glDisable(GL_CULL_FACE);
        particleShader_->use();
        particleShader_->setMat4("view", lastView_);
        particleShader_->setMat4("projection", lastProjection_);
        drawParticles(lightVertices_, 0.5f);
        glEnable(GL_CULL_FACE);
        glDepthMask(GL_TRUE);
        glDisable(GL_BLEND);
    }

    // 2. Blur, alternating horizontal and vertical between the two targets
    glDisable(GL_DEPTH_TEST);
    bloomShader_->use();
    bloomShader_->setInt("image", 0);
    bloomShader_->setFloat("gain", 1.0f);
    glActiveTexture(GL_TEXTURE0);
    glBindVertexArray(fullscreenVao_);
    for (int pass = 0; pass < bloomPasses_; ++pass) {
        // Later passes reach further, which gives a wide, soft falloff
        const float reach = bloomSpread_ * static_cast<float>(pass + 1);
        glBindFramebuffer(GL_FRAMEBUFFER, bloomFbo_[1]);
        glBindTexture(GL_TEXTURE_2D, bloomTex_[0]);
        bloomShader_->setVec2("texelStep", reach / bloomWidth_, 0.0f);
        glDrawArrays(GL_TRIANGLES, 0, 3);

        glBindFramebuffer(GL_FRAMEBUFFER, bloomFbo_[0]);
        glBindTexture(GL_TEXTURE_2D, bloomTex_[1]);
        bloomShader_->setVec2("texelStep", 0.0f, reach / bloomHeight_);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }

    // 3. Add the blurred glow over the frame
    glBindFramebuffer(GL_FRAMEBUFFER, screenFbo);
    glViewport(viewport[0], viewport[1], viewport[2], viewport[3]);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glBindTexture(GL_TEXTURE_2D, bloomTex_[0]);
    bloomShader_->setVec2("texelStep", 0.0f, 0.0f);
    bloomShader_->setFloat("gain", bloomStrength_);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);
    glBindVertexArray(0);
    glBindTexture(GL_TEXTURE_2D, 0);
}
