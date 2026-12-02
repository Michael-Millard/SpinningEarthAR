#ifndef MY_CHRISTMAS_SCENE_HPP
#define MY_CHRISTMAS_SCENE_HPP

#include <my_cli.hpp>
#include <my_marker.hpp>
#include <my_scene.hpp>
#include <my_shader.hpp>

#include <christmas/aurora.hpp>
#include <christmas/big_tree.hpp>
#include <christmas/bloom.hpp>
#include <christmas/common.hpp>
#include <christmas/fairy_lights.hpp>
#include <christmas/models.hpp>
#include <christmas/moon.hpp>
#include <christmas/particles.hpp>
#include <christmas/shooting_star.hpp>
#include <christmas/skaters.hpp>
#include <christmas/sleigh.hpp>
#include <christmas/snow.hpp>
#include <christmas/snow_globe.hpp>
#include <christmas/track.hpp>
#include <christmas/train.hpp>

#include <memory>
#include <vector>

namespace YAML { class Node; }

// Christmas village: a layout of models read from a YAML file (see config/christmas.yaml),
// with a train, a sleigh, skaters, fairy lights and weather.
//
// The village either sits on a printed ArUco marker (`anchor: marker`) or follows the hand
// (`anchor: hand`). With `anchor: marker`, whenever the marker isn't in sight (or there is
// no webcam) it shows the idle view instead: mid-screen, tipped towards the camera, turning.
//
// This class places the village, lights it and runs the drawing passes. Each thing in the
// village is a class of its own under include/christmas/, which reads its own block of the
// config and adds what it draws each frame to a list:
//   - solid things that move add DrawItems (see updateMoving),
//   - see-through things add particles (see drawEffects).
// Where everything is depends only on the clock, so a frame can be redrawn exactly.
class ChristmasScene : public Scene {
public:
    explicit ChristmasScene(const CLIOptions& options);

    const char* name() const override { return "christmas"; }
    void render(const FrameContext& frame) override;
    glm::vec3 backgroundTint() const override { return backgroundTint_; }
    float backgroundSaturation() const override { return backgroundSaturation_; }

private:
    enum class Pass { Colour, GlowOnly };

    void setupMarker(const YAML::Node& marker);
    void buildLayout(const YAML::Node& layout);
    void setupLampLight(const YAML::Node& lamps);

    // The steps of render(), in order
    void updateMoving(float time);
    void drawSolid(const glm::mat4& villageToWorld, Pass pass);
    void drawEffects(const christmas::EffectFrame& frame);
    void drawGlow(const christmas::EffectFrame& frame);

    std::unique_ptr<Shader> shader_;
    christmas::ModelLibrary models_;

    // --- Where the village is ---
    // Idle and hand views
    float unitsPerMetre_ = 0.3f;        // world units per metre of village
    float tiltDeg_ = 25.0f;             // tips the village towards the camera
    float spinDegPerSec_ = 6.0f;
    float spinDeg_ = 0.0f;
    float idleCentreHeight_ = 0.0f;     // idle view: metres above the village's foot of the point placed mid-screen
    // Marker view
    std::unique_ptr<MarkerTracker> markerTracker_;  // null when anchored to the hand
    glm::mat4 villageToMarker_{1.0f};               // village space (cm) -> marker space (m)

    // --- Lighting, in village space (x east, y up, z south) so it turns with the village ---
    glm::vec3 lightDirection_{0.45f, 1.0f, 0.6f};
    glm::vec3 lightColor_{0.48f, 0.45f, 0.40f};
    glm::vec3 skyColor_{0.50f, 0.55f, 0.66f};
    glm::vec3 groundColor_{0.30f, 0.31f, 0.36f};
    // Lamp posts light what is around them
    std::vector<glm::vec3> lampPositions_;  // lantern positions, village space (cm)
    glm::vec3 lampLightColor_{0.0f};        // colour times strength
    float lampLightRadius_ = 10.0f;         // metres

    // --- Night look ---
    // The webcam feed is darkened and cooled, and `*_glow` meshes (windows, lanterns) are
    // drawn unlit and bright with a soft halo.
    glm::vec3 backgroundTint_{1.0f};
    float backgroundSaturation_ = 1.0f;
    float glowBrightness_ = 1.0f;
    christmas::Bloom bloom_;

    // --- What is in the village ---
    std::vector<christmas::Instance> instances_;    // everything that stands still
    std::vector<christmas::DrawItem> moving_;       // everything that doesn't, this frame
    christmas::Track track_;
    christmas::Train train_;
    christmas::Sleigh sleigh_;
    christmas::Skaters skaters_;
    christmas::LightString lightString_;    // how all the fairy lights blink
    christmas::PineLights pineLights_;
    christmas::BigTree bigTree_;
    christmas::Moon moon_;
    christmas::ShootingStar shootingStar_;
    christmas::Snow snow_;
    christmas::Aurora aurora_;
    christmas::SnowGlobe globe_;

    // --- Particles ---
    std::unique_ptr<christmas::ParticleBatch> particles_;   // null if nothing needs it
    christmas::ParticleList lights_;    // this frame's lights that are dots: drawn again for their halo
    christmas::ParticleList scratch_;   // reused for whatever is being drawn next
};

#endif // MY_CHRISTMAS_SCENE_HPP
