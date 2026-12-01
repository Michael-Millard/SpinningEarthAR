#include <my_christmas_scene.hpp>

#include <cmath>
#include <filesystem>
#include <iostream>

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

} // namespace

ChristmasScene::~ChristmasScene() {
    glDeleteFramebuffers(2, bloomFbo_);
    glDeleteTextures(2, bloomTex_);
    glDeleteRenderbuffers(1, &bloomDepth_);
    glDeleteVertexArrays(1, &fullscreenVao_);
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
    const glm::mat4 trackToVillage = glm::translate(glm::mat4(1.0f), mapToVillage(centre.x, centre.y, valueOr(track, "height", 0.0f)))
        * rotateY(valueOr(track, "rot", 0.0f))
        * glm::scale(glm::mat4(1.0f), glm::vec3(scale))
        * glm::translate(glm::mat4(1.0f), -centroid);

    for (const Placed& p : placed) {
        Model* model = getModelByPath(p.piece->path, "Track piece");
        if (!model) continue;
        instances_.push_back({model, trackToVillage * glm::translate(glm::mat4(1.0f), p.pos) * rotateY(-p.heading)});
    }

    // Park the train halfway along one piece of the loop (it doesn't move yet)
    if (track["train"]) {
        const YAML::Node& train = track["train"];
        Model* model = getModelByPath(train["path"].as<std::string>(), "Train");
        const size_t index = std::min(placed.size() - 1, static_cast<size_t>(valueOr(train, "on_piece", 0)));
        if (model) {
            const Placed& p = placed[index];
            glm::vec3 middle = p.pos
                + glm::vec3(rotateY(-p.heading) * glm::vec4(p.piece->end.x * 0.5f, 0.0f, p.piece->end.y * 0.5f, 0.0f));
            middle.y += valueOr(train, "rail_top_cm", 9.0f);
            // The train model faces -X; turn it round if it should face the direction of travel
            const float facing = valueOr(train, "reverse", false) ? 0.0f : 180.0f;
            instances_.push_back({model, trackToVillage * glm::translate(glm::mat4(1.0f), middle)
                * rotateY(-(p.heading + p.piece->heading * 0.5f) + facing)});
        }
    }
}

void ChristmasScene::render(const FrameContext& frame) {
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

    drawInstances(villageToWorld, Pass::Colour);
    if (bloomStrength_ > 0.0f) {
        renderBloom(villageToWorld);
    }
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
    for (const Instance& instance : instances_) {
        shader_->setMat4("model", villageToWorld * instance.transform);
        for (Mesh& mesh : instance.model->meshes()) {
            const bool glow = isGlowMesh(mesh);
            shader_->setFloat("lit", glow ? 0.0f : litForSolid);
            shader_->setFloat("emissive", glow ? glowBrightness_ : 0.0f);
            mesh.draw(*shader_);
        }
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
