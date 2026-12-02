#ifndef MY_CHRISTMAS_SCENE_HPP
#define MY_CHRISTMAS_SCENE_HPP

#include <my_cli.hpp>
#include <my_marker.hpp>
#include <my_model.hpp>
#include <my_scene.hpp>
#include <my_shader.hpp>

#include <christmas/big_tree.hpp>
#include <christmas/bloom.hpp>
#include <christmas/common.hpp>
#include <christmas/fairy_lights.hpp>
#include <christmas/models.hpp>
#include <christmas/particles.hpp>
#include <christmas/skaters.hpp>
#include <christmas/sleigh.hpp>
#include <christmas/snow_globe.hpp>
#include <christmas/track.hpp>
#include <christmas/train.hpp>

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace YAML { class Node; }

// Christmas village: a layout of static models read from a YAML file (see config/christmas.yaml).
//
// The village either sits on a printed ArUco marker (`anchor: marker`) or follows the hand
// (`anchor: hand`). Without a webcam frame it always uses the hand-following view.
//
// "Village space" is in centimetres, Y-up, matching the model files. The layout file uses
// map coordinates in metres instead: [x, y] with x to the east and y to the north, which
// lands at village-space (x, 0, -y).
class ChristmasScene : public Scene {
public:
    explicit ChristmasScene(const CLIOptions& options);
    ~ChristmasScene() override;

    const char* name() const override { return "christmas"; }
    void render(const FrameContext& frame) override;
    glm::vec3 backgroundTint() const override { return backgroundTint_; }
    float backgroundSaturation() const override { return backgroundSaturation_; }

private:
    using Instance = christmas::Instance;
    using DrawItem = christmas::DrawItem;
    using ParticleVertex = christmas::ParticleVertex;
    static bool isGlowMesh(const Mesh& mesh);

    // Everything that moves or changes, placed afresh every frame by updateMotion()
    std::vector<DrawItem> moving_;

    christmas::Track track_;
    christmas::Train train_;

    christmas::Sleigh sleigh_;
    christmas::Skaters skaters_;

    std::unique_ptr<Shader> shader_;
    christmas::ModelLibrary models_;
    christmas::LightString lightString_;    // how all the fairy lights blink
    std::vector<Instance> instances_;

    float unitsPerMetre_ = 0.3f;        // world units per metre of village
    float tiltDeg_ = 25.0f;             // tips the village towards the camera
    float spinDegPerSec_ = 6.0f;
    float spinDeg_ = 0.0f;

    // Marker anchor
    std::unique_ptr<MarkerTracker> markerTracker_;  // null when anchored to the hand
    glm::mat4 villageToMarker_{1.0f};               // village space (cm) -> marker space (m)
    // Lighting, in village space (x east, y up, z south) so it turns with the village
    glm::vec3 lightDirection_{0.45f, 1.0f, 0.6f};
    glm::vec3 lightColor_{0.48f, 0.45f, 0.40f};
    glm::vec3 skyColor_{0.50f, 0.55f, 0.66f};
    glm::vec3 groundColor_{0.30f, 0.31f, 0.36f};

    // Lamp posts light what is around them
    std::vector<glm::vec3> lampPositions_;  // lantern positions, village space (cm)
    glm::vec3 lampLightColor_{0.0f};        // colour times strength
    float lampLightRadius_ = 10.0f;         // metres
    void setupLampLight(const YAML::Node& lamps);

    // Night look: the webcam feed is darkened and cooled, and `*_glow` meshes (windows,
    // lanterns, fairy lights) are drawn unlit and bright with a soft halo (bloom).
    glm::vec3 backgroundTint_{1.0f};
    float backgroundSaturation_ = 1.0f;
    float glowBrightness_ = 1.0f;
    christmas::Bloom bloom_;            // the halo round them

    void setupMarker(const YAML::Node& marker);
    void buildLayout(const YAML::Node& layout);
    void updateMotion(float time);

    // --- Atmosphere: everything see-through, drawn after the solid village ---
    void setupAtmosphere(const YAML::Node& config);
    void drawAtmosphere(const glm::mat4& view, const glm::mat4& projection,
                        const glm::mat4& villageToWorld, float time);

    // Moon: a bright textured ball in the sky
    Model* moonModel_ = nullptr;
    glm::mat4 moonToVillage_{1.0f};
    float moonSpinDegPerSec_ = 0.0f;
    float moonBrightness_ = 0.8f;

    // Camera-facing dots, rebuilt every frame and drawn in one go
    std::unique_ptr<christmas::ParticleBatch> particles_;   // null if nothing needs it
    std::vector<ParticleVertex> particleVertices_;

    christmas::PineLights pineLights_;
    christmas::BigTree bigTree_;
    std::vector<ParticleVertex> lightVertices_;     // this frame's lights that are dots, drawn in both passes

    // Snow: each flake falls down its own column and wraps round to the top
    struct Snowflake {
        glm::vec2 at;           // metres from the snow's centre
        float startHeight;      // 0..1 of the fall at time 0
        float speed;            // metres per second
        float size;             // metres
        float phase;
    };
    std::vector<Snowflake> snowflakes_;
    glm::vec2 snowCentre_{0.0f};
    float snowTop_ = 26.0f;
    float snowSway_ = 0.5f;
    float snowOpacity_ = 0.85f;
    glm::vec3 snowColor_{0.85f, 0.90f, 1.0f};

    christmas::SnowGlobe globe_;

    // Shooting star: every so often a bright streak crosses the sky on a downward diagonal
    float starEvery_ = 0.0f;                // seconds between stars; 0 turns them off
    float starDuration_ = 1.1f;             // seconds each one lasts
    glm::vec2 starHeight_{30.0f, 40.0f};    // metres: where it starts, somewhere in this range
    float starRadius_ = 26.0f;              // metres from the centre it can start
    float starTravel_ = 30.0f;              // metres it covers
    glm::vec2 starSlopeDeg_{18.0f, 40.0f};  // how steeply it falls, somewhere in this range
    float starTail_ = 9.0f;                 // metres
    float starSize_ = 0.9f;                 // metres across at the head
    glm::vec3 starColor_{0.60f, 0.85f, 1.0f};
    float starBrightness_ = 1.8f;
    void buildShootingStar(const glm::mat4& villageToWorld, const glm::vec3& right, const glm::vec3& up, float time);

    // Aurora: wavy curtains of light, each an arc of a circle in the sky
    struct AuroraRibbon {
        float radius;       // metres
        float startDeg;
        float endDeg;
        float baseHeight;   // metres
        float height;       // metres
        float phase;
    };
    std::vector<AuroraRibbon> auroraRibbons_;
    std::unique_ptr<Shader> auroraShader_;
    unsigned int auroraVao_ = 0;
    unsigned int auroraVbo_ = 0;
    int auroraVertexCount_ = 0;
    glm::vec2 auroraCentre_{0.0f};
    float auroraStrength_ = 0.5f;
    glm::vec3 auroraLowColor_{0.20f, 1.0f, 0.55f};
    glm::vec3 auroraHighColor_{0.55f, 0.30f, 0.95f};

    enum class Pass { Colour, GlowOnly };
    void drawInstances(const glm::mat4& villageToWorld, Pass pass);
};

#endif // MY_CHRISTMAS_SCENE_HPP
