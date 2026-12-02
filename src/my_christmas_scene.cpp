#include <my_christmas_scene.hpp>

#include <christmas/config.hpp>

#include <cmath>
#include <iostream>
#include <set>
#include <string>

using namespace christmas;

namespace {

// Parts that give off light are separate meshes named "<asset>_glow"
bool isGlowMesh(const Mesh& mesh) {
    auto endsWithGlow = [](const std::string& name) {
        static const std::string suffix = "_glow";
        return name.size() >= suffix.size()
            && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    return endsWithGlow(mesh.meshName_) || endsWithGlow(mesh.nodeName_);
}

} // namespace

ChristmasScene::ChristmasScene(const CLIOptions& options) {
    YAML::Node config = YAML::LoadFile(options.christmasConfigPath);

    const std::string vertexShaderPath = valueOr(config, "vertex_shader_path", options.earthVertexShaderPath);
    const std::string fragmentShaderPath = valueOr(config, "fragment_shader_path", std::string("shaders/village_shader.fs"));
    shader_ = std::make_unique<Shader>(vertexShaderPath.c_str(), fragmentShaderPath.c_str());
    models_.configure(config);

    unitsPerMetre_ = valueOr(config, "units_per_metre", unitsPerMetre_);
    tiltDeg_ = valueOr(config, "tilt_deg", tiltDeg_);
    spinDegPerSec_ = valueOr(config, "spin_deg_per_sec", spinDegPerSec_);
    spinDeg_ = valueOr(config, "spin_start_deg", 0.0f);
    idleCentreHeight_ = valueOr(config, "idle_centre_height", idleCentreHeight_);
    lightDirection_ = vec3Or(config, "light_direction", lightDirection_);
    lightColor_ = vec3Or(config, "light_color", lightColor_);
    skyColor_ = vec3Or(config, "sky_color", skyColor_);
    groundColor_ = vec3Or(config, "ground_color", groundColor_);

    backgroundTint_ = vec3Or(config, "background_tint", backgroundTint_);
    backgroundSaturation_ = valueOr(config, "background_saturation", backgroundSaturation_);
    glowBrightness_ = valueOr(config, "glow_brightness", glowBrightness_);
    bloom_.configure(config);

    const std::string anchor = valueOr(config, "anchor", std::string("hand"));
    if (anchor == "marker") {
        setupMarker(config["marker"]);
    } else if (anchor != "hand") {
        std::cout << "Christmas scene: unknown anchor '" << anchor << "' (expected 'marker' or 'hand'); using hand" << std::endl;
    }

    // Everything that stands still goes into instances_ first, because the lamp light,
    // the pine lights and the big tree look through it for the models they belong to.
    if (config["layout"]) buildLayout(config["layout"]);
    if (config["track"]) {
        track_.setup(config["track"], models_, instances_);
        if (config["track"]["train"]) train_.setup(config["track"]["train"], track_, models_);
    }
    if (config["sleigh"]) sleigh_.setup(config["sleigh"], models_);
    if (config["skaters"]) skaters_.setup(config["skaters"], models_);
    if (config["snow_globe"]) globe_.setup(config["snow_globe"], models_, instances_);
    if (config["lamp_light"]) setupLampLight(config["lamp_light"]);
    if (config["tree_lights"]) {
        lightString_.configure(config["tree_lights"]);
        pineLights_.setup(config["tree_lights"], models_, instances_);
    }
    if (config["big_tree"]) bigTree_.setup(config["big_tree"], models_, instances_);
    if (config["moon"]) moon_.setup(config["moon"], models_);
    if (config["shooting_star"]) shootingStar_.setup(config["shooting_star"]);
    if (config["snow"]) snow_.setup(config["snow"]);
    if (config["aurora"]) aurora_.setup(config["aurora"]);

    const bool needParticles = !snow_.empty() || train_.hasSmoke() || train_.hasLights() || !pineLights_.empty()
        || sleigh_.hasLights() || sleigh_.hasTrail() || shootingStar_.enabled();
    if (needParticles) {
        particles_ = std::make_unique<ParticleBatch>();
        particles_->setMinPixels(valueOr(config, "particle_min_pixels", 3.0f));
    }

    if (models_.missingCount() > 0) {
        std::cout << "Christmas scene: " << models_.missingCount() << " model file(s) not found and skipped.\n"
                  << "  The WillowBoxArt pack isn't stored in this repo; see CREDITS.md for where to\n"
                  << "  download it and extract it to 3d_models/christmas/willowboxart/.\n";
    }
    std::cout << "Christmas scene: " << instances_.size() << " objects placed, "
              << models_.loadedCount() << " model files loaded." << std::endl;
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

void ChristmasScene::buildLayout(const YAML::Node& layout) {
    for (const auto& item : layout) {
        const std::string name = item["model"].as<std::string>();
        Model* model = models_.get(name);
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

// Every placed lamp post becomes a small light at the height of its lantern
void ChristmasScene::setupLampLight(const YAML::Node& lamps) {
    const int kMaxLamps = 32;   // MAX_LAMPS in the village shader
    const float height = valueOr(lamps, "height", 3.3f) * kCmPerMetre;
    lampLightRadius_ = valueOr(lamps, "radius", lampLightRadius_);
    lampLightColor_ = vec3Or(lamps, "color", glm::vec3(1.0f, 0.78f, 0.45f)) * valueOr(lamps, "strength", 0.9f);

    std::set<Model*> models;
    if (lamps["models"]) {
        for (const auto& item : lamps["models"]) {
            if (Model* model = models_.get(item.as<std::string>())) models.insert(model);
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

void ChristmasScene::render(const FrameContext& frame) {
    updateMoving(frame.elapsedTime);

    glm::mat4 view = frame.view;
    glm::mat4 projection = frame.projection;
    glm::mat4 villageToWorld;

    const bool onMarker = markerTracker_ && frame.cameraFrame
        && markerTracker_->update(*frame.cameraFrame, frame.deltaTime);
    if (onMarker) {
        // On the marker: the world is marker space, seen through the real camera's lens
        view = markerTracker_->view();
        projection = markerTracker_->projection(0.02f, 50.0f);
        villageToWorld = villageToMarker_;
    } else {
        // Scaled down, tipped towards the camera and slowly turning about its own axis
        spinDeg_ = std::fmod(spinDeg_ + spinDegPerSec_ * frame.deltaTime, 360.0f);
        const glm::mat4 tipped = glm::rotate(glm::mat4(1.0f), glm::radians(tiltDeg_), glm::vec3(1.0f, 0.0f, 0.0f))
            * rotateY(spinDeg_)
            * glm::scale(glm::mat4(1.0f), glm::vec3(unitsPerMetre_ / kCmPerMetre));
        if (markerTracker_) {
            // Idle view, until the marker is found: in the middle of the screen (the world's
            // origin), turning on the spot
            villageToWorld = tipped * glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -idleCentreHeight_ * kCmPerMetre, 0.0f));
        } else {
            // Following the hand
            villageToWorld = glm::translate(glm::mat4(1.0f), frame.anchorPos) * tipped;
        }
    }

    // In a snow globe the village stands on the globe's base
    if (globe_.enabled() && globe_.lift() != 0.0f) {
        villageToWorld = villageToWorld * glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, globe_.lift() * kCmPerMetre, 0.0f));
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

    const EffectFrame effectFrame(view, projection, villageToWorld, frame.elapsedTime);
    drawSolid(villageToWorld, Pass::Colour);
    drawEffects(effectFrame);
    bloom_.render([&]() { drawGlow(effectFrame); });
    globe_.draw(view, projection, villageToWorld);
}

// Rebuilds moving_ for this moment in time
void ChristmasScene::updateMoving(float time) {
    moving_.clear();
    train_.update(time, moving_);
    sleigh_.update(time, moving_);
    skaters_.update(time, moving_);
    bigTree_.update(time, lightString_, moving_);
    moon_.update(time, moving_);
}

// The solid village: everything in instances_ and moving_. Expects shader_ to be in use
// with the view, projection and lighting already set. Pass::GlowOnly draws everything
// that doesn't glow black, so solid objects still hide the glow behind them.
void ChristmasScene::drawSolid(const glm::mat4& villageToWorld, Pass pass) {
    const float litForSolid = pass == Pass::Colour ? 1.0f : 0.0f;
    const std::set<const Mesh*>& hidden = bigTree_.hiddenMeshes();
    shader_->setVec3("selfLight", glm::vec3(0.0f));
    for (const Instance& instance : instances_) {
        shader_->setMat4("model", villageToWorld * instance.transform);
        for (Mesh& mesh : instance.model->meshes()) {
            if (!hidden.empty() && hidden.count(&mesh)) continue;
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

// The see-through things. They are tested against the solid village's depth, so buildings
// hide what is behind them, but they don't write depth themselves, so they never hide
// each other. The order here is the order they are layered in.
void ChristmasScene::drawEffects(const EffectFrame& frame) {
    lights_.clear();
    if (!aurora_.enabled() && !particles_) return;

    glEnable(GL_BLEND);
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);    // curtains and dots are seen from both sides

    aurora_.draw(frame);

    if (particles_) {
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        particles_->begin(frame.view, frame.projection);

        // Lights are kept in lights_ so that drawGlow() can draw them again for their halo
        scratch_.clear();
        pineLights_.build(frame, lightString_, lights_);
        sleigh_.buildLights(frame, lightString_, lights_, scratch_);
        sleigh_.buildTrail(frame, lights_);
        train_.buildLights(frame, lightString_, lights_);
        shootingStar_.build(frame, globe_, lights_);
        particles_->draw(scratch_, 0.02f);      // the sleigh's ropes: hard-edged strips
        particles_->draw(lights_, 0.5f);

        scratch_.clear();
        train_.buildSmoke(frame, scratch_);
        particles_->draw(scratch_, 0.9f);

        scratch_.clear();
        snow_.build(frame, globe_, scratch_);
        particles_->draw(scratch_, 0.6f);
    }

    glEnable(GL_CULL_FACE);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
}

// Everything that glows, on black, for the bloom pass: the village's glowing parts, and
// the lights that are dots rather than meshes
void ChristmasScene::drawGlow(const EffectFrame& frame) {
    shader_->use();
    drawSolid(frame.villageToWorld, Pass::GlowOnly);
    if (lights_.empty() || !particles_) return;

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);
    particles_->begin(frame.view, frame.projection);
    particles_->draw(lights_, 0.5f);
    glEnable(GL_CULL_FACE);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
}
