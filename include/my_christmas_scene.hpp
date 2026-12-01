#ifndef MY_CHRISTMAS_SCENE_HPP
#define MY_CHRISTMAS_SCENE_HPP

#include <my_cli.hpp>
#include <my_marker.hpp>
#include <my_model.hpp>
#include <my_scene.hpp>
#include <my_shader.hpp>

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
    struct Instance {
        Model* model;
        glm::mat4 transform;    // model space -> village space
    };
    static bool isGlowMesh(const Mesh& mesh);

    // Something that moves: placed afresh every frame by updateMotion()
    struct DrawItem {
        Mesh* mesh;
        glm::mat4 model;        // model space -> village space
        glm::mat4 meshModel;    // extra per-mesh transform in model space (spinning wheels)
        float emissive = 0.0f;  // above 0: drawn unlit at this brightness whatever the mesh is called (the moon)
        bool alsoLit = false;   // with emissive: keep the ordinary lighting and add the glow on top
        glm::vec3 selfLight{0.0f};  // extra light added to the ordinary lighting (the lamp-lit sleigh)
    };
    std::vector<DrawItem> moving_;

    // --- Train ---
    // The loop as a chain of straights and arcs in the track kit's own space (cm), so
    // a distance along the loop can be turned into a position and heading.
    struct TrackSegment {
        glm::vec3 start{0.0f};
        float heading = 0.0f;       // degrees at the start; h points along (cos h, 0, sin h)
        float length = 0.0f;
        float radius = 0.0f;        // 0 for a straight; positive turns towards +Z
        float startDistance = 0.0f; // distance along the loop where this segment begins
    };
    std::vector<TrackSegment> trackPath_;
    float trackLength_ = 0.0f;
    glm::mat4 trackToVillage_{1.0f};
    void sampleTrack(float distance, glm::vec3& position, float& headingDeg) const;

    // The train model is several objects. Each car (and each coupler) is steered on its own
    // from two points along its length, so the train bends round the curves.
    struct TrainWheel {
        Mesh* mesh;
        glm::vec3 centre;       // axle, in model space
        float radius;
    };
    struct TrainCar {
        std::vector<Mesh*> body;
        std::vector<TrainWheel> wheels;
        float frontX = 0.0f;    // the two points that are held on the track (model X, cm)
        float rearX = 0.0f;
        glm::vec3 boundsMin{0.0f};
        glm::vec3 boundsMax{0.0f};
        std::vector<glm::vec3> bulbs;   // Christmas lights along both sides (model space, cm)
    };
    std::vector<TrainCar> trainCars_;
    float trainSpeed_ = 0.0f;       // kit cm per second along the loop
    float trainStart_ = 0.0f;       // kit cm along the loop at time 0
    float trainDirection_ = 1.0f;   // -1 runs the loop the other way
    float railTop_ = 9.0f;

    // Train lights: coloured bulbs along the sides of each car, a headlamp on the engine,
    // and some warm light on the train itself
    bool trainLights_ = false;
    glm::vec3 trainSelfLight_{0.0f};
    float trainBulbSize_ = 0.18f;           // metres
    bool haveHeadlamp_ = false;
    glm::vec3 headlamp_{0.0f};              // engine model space, cm
    glm::vec3 headlampColor_{1.0f, 0.85f, 0.55f};
    float headlampBrightness_ = 1.6f;
    float headlampSize_ = 0.45f;            // metres
    float headlampBeam_ = 0.25f;            // strength of the glow thrown ahead of the engine
    void setupTrainLights(const YAML::Node& lights);
    void buildTrainLights(const glm::mat4& villageToWorld, const glm::vec3& right, const glm::vec3& up, float time);

    // --- Sleigh ---
    // The sleigh, Santa and the reindeer fly a banked circle above the village. Each one
    // is placed on the circle by how far ahead of the sleigh it is.
    struct Flyer {
        Model* model;
        float ahead;            // metres along the flight path in front of the sleigh
        glm::vec3 offset;       // metres: x to the flyer's right, y up, z forward
        float scale;
        float phase;            // offsets the bobbing so the team doesn't move as one
        float gallop;           // how much of the bob and pitch this flyer gets (0 = rides rigidly)
    };
    std::vector<Flyer> flyers_;
    glm::vec2 flightCentre_{0.0f};
    float flightRadius_ = 16.0f;
    float flightHeight_ = 17.0f;
    float flightDegPerSec_ = 18.0f;
    float flightStartDeg_ = 0.0f;
    float flightBankDeg_ = 12.0f;
    float flightWave_ = 1.0f;       // metres the whole path rises and falls round the loop
    float bobHeight_ = 0.35f;
    float bobPitchDeg_ = 7.0f;
    float bobPeriod_ = 0.9f;

    // --- Skaters ---
    // They circle a loop on the rink: out along one arc, round a half-circle turn, back
    // along a smaller arc, and round again. All in map metres round skateCentre_.
    struct Skater {
        Model* model;
        float speed;        // metres per second along the loop
        float lane;         // metres outside (+) or inside (-) the loop's centre line
        float start;        // 0..1 of the way round the loop at time 0
        float scale;
        float phase;        // offsets the side-to-side sway
    };
    std::vector<Skater> skaters_;
    glm::vec2 skateCentre_{0.0f};
    float skateInner_ = 11.0f;
    float skateOuter_ = 15.0f;
    float skateStartDeg_ = 252.0f;
    float skateEndDeg_ = 326.0f;
    float skateHeight_ = 0.06f;     // top of the ice
    float skateSwayDeg_ = 7.0f;
    float skateStride_ = 1.4f;      // seconds per left-right sway
    void setupSkaters(const YAML::Node& skaters);
    glm::mat4 skaterToVillage(const Skater& skater, float time) const;

    // Sleigh lights: lamps down both sides of the sleigh, and ropes strung with Christmas
    // lights running from the sleigh along each line of reindeer
    bool sleighLights_ = false;
    std::vector<glm::mat4> flyerTransforms_;    // this frame's flyers_, model space -> village space
    int sleighFlyer_ = -1;                      // index of the sleigh in flyers_
    std::vector<int> teamFlyers_[2];            // reindeer down the left and right lines, nearest first
    glm::vec3 sleighSelfLight_{0.0f};           // warm light on the sleigh, Santa and the reindeer
    glm::vec3 lampColor_{1.0f, 0.80f, 0.45f};
    float lampBrightness_ = 1.5f;
    float lampSize_ = 0.3f;                     // metres
    float lampBeam_ = 0.2f;                     // strength of the soft pool of light under each lamp
    std::vector<glm::vec3> lampPoints_;         // sleigh model space, cm
    glm::vec3 ropeFrom_{45.0f, 75.0f, 150.0f};  // on the sleigh, cm; x is mirrored for the other side
    glm::vec3 ropeOnReindeer_{0.0f, 105.0f, 0.0f};
    float ropeWidth_ = 0.05f;                   // metres
    float ropeSag_ = 0.25f;                     // metres each span dips in the middle
    float ropeBulbSpacing_ = 0.45f;             // metres
    float ropeBulbSize_ = 0.2f;
    glm::vec3 ropeColor_{0.45f, 0.30f, 0.16f};
    glm::mat4 flyerToVillage(const Flyer& flyer, float time) const;

    // Sleigh trail: golden sparkles shed behind the sleigh, drifting down and twinkling out
    int trailCount_ = 0;
    float trailLife_ = 2.8f;                    // seconds
    glm::vec3 trailFrom_{0.0f, 70.0f, -160.0f}; // back of the sleigh, model space, cm
    float trailSpread_ = 0.6f;                  // metres
    float trailFall_ = 0.6f;                    // metres per second
    glm::vec2 trailSize_{0.32f, 0.06f};         // metres across, new and old
    glm::vec3 trailColor_{1.0f, 0.80f, 0.30f};
    float trailBrightness_ = 1.6f;
    void buildSleighTrail(const glm::mat4& villageToWorld, const glm::vec3& right, const glm::vec3& up, float time);

    void buildSleighLights(const glm::mat4& villageToWorld, const glm::vec3& right, const glm::vec3& up,
                           const glm::vec3& cameraPos, float time);

    std::unique_ptr<Shader> shader_;
    std::map<std::string, std::unique_ptr<Model>> models_;  // keyed by file path
    std::map<std::string, std::string> modelPaths_;         // layout name -> file path
    std::set<std::string> missingFiles_;
    std::vector<Instance> instances_;

    std::string villageModelDir_ = "3d_models/christmas/village";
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
    float bloomStrength_ = 0.0f;        // 0 turns the halo off
    float bloomSpread_ = 1.0f;
    int bloomPasses_ = 3;

    // Bloom render targets, a fraction of the window's resolution
    std::unique_ptr<Shader> bloomShader_;
    unsigned int bloomFbo_[2] = {0, 0};
    unsigned int bloomTex_[2] = {0, 0};
    unsigned int bloomDepth_ = 0;
    unsigned int fullscreenVao_ = 0;
    int bloomWidth_ = 0;
    int bloomHeight_ = 0;

    // Returns nullptr (after warning once) if the model's file is missing or unreadable
    Model* getModel(const std::string& name);
    Model* getModelByPath(const std::string& path, const std::string& label);

    void setupMarker(const YAML::Node& marker);
    void buildLayout(const YAML::Node& layout);
    void buildTrack(const YAML::Node& track);
    void setupTrain(const YAML::Node& train);
    void setupSleigh(const YAML::Node& sleigh);
    void updateMotion(float time);
    glm::mat4 carToVillage(const TrainCar& car, float time) const;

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
    struct ParticleVertex {
        glm::vec3 position;     // world space
        glm::vec2 uv;
        glm::vec4 color;
    };
    std::unique_ptr<Shader> particleShader_;
    unsigned int particleVao_ = 0;
    unsigned int particleVbo_ = 0;
    std::vector<ParticleVertex> particleVertices_;
    void addParticle(const glm::vec3& worldPos, float worldSize, const glm::vec4& color,
                     const glm::vec3& right, const glm::vec3& up);
    static void addParticleTo(std::vector<ParticleVertex>& out, const glm::vec3& worldPos, float worldSize,
                              const glm::vec4& color, const glm::vec3& right, const glm::vec3& up);
    void flushParticles(float softness);
    void drawParticles(const std::vector<ParticleVertex>& vertices, float softness);

    // Tree lights: a string of coloured bulbs wound round each tree, blinking through a
    // cycle of patterns like a shop-bought set
    struct Bulb {
        glm::vec3 position;     // model space, cm, just outside the tree's surface
    };
    struct LitTree {
        const std::vector<Bulb>* bulbs;
        glm::mat4 transform;    // model space -> village space
        float timeOffset;       // so the trees aren't all in step
    };
    enum class LightPattern { Steady, Alternate, Chase, Fade, Twinkle, Colours };
    std::map<Model*, std::vector<Bulb>> bulbsByModel_;
    std::vector<LitTree> litTrees_;
    std::vector<LightPattern> lightPatterns_;
    std::vector<glm::vec3> lightColors_;
    float lightPatternSeconds_ = 6.0f;
    float lightSize_ = 0.2f;            // metres
    float lightBrightness_ = 1.4f;
    std::vector<ParticleVertex> lightVertices_;     // this frame's bulbs, drawn in both passes
    glm::mat4 lastView_{1.0f};
    glm::mat4 lastProjection_{1.0f};
    void setupTreeLights(const YAML::Node& lights);

    // The big decorated tree: its star glows, and its string of lights is split into
    // separate bulbs that blink through the same patterns as the pines
    std::set<const Mesh*> hiddenMeshes_;    // drawn by updateMotion() instead of with the static layout
    std::vector<Mesh> bigTreeBulbs_;        // one mesh per bulb, ordered from the bottom of the tree up
    std::vector<Mesh> bigTreeWires_;        // the rest of the lights part (the wire)
    std::vector<Mesh*> bigTreeStar_;
    std::vector<glm::mat4> bigTreeTransforms_;  // one per placed tree
    float bigTreeBulbBrightness_ = 1.5f;
    float bigTreeStarBrightness_ = 1.3f;
    float bigTreeStarPulse_ = 0.15f;
    void setupBigTree(const YAML::Node& tree);
    static float bulbLevel(LightPattern pattern, int bulb, int colorCount, float time);
    void buildTreeLights(const glm::mat4& villageToWorld, const glm::vec3& right, const glm::vec3& up, float time);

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

    // Smoke: puffs left behind by the engine's chimney, rising and thinning
    bool smokeEnabled_ = false;
    int smokeCar_ = -1;             // index into trainCars_ of the car with the chimney
    glm::vec3 chimney_{0.0f};       // model space, cm
    int smokePuffs_ = 36;
    float smokeLife_ = 3.0f;        // seconds
    float smokeRise_ = 1.6f;        // metres per second
    glm::vec2 smokeSize_{0.5f, 2.4f};   // metres across, new and old
    float smokeOpacity_ = 0.45f;
    glm::vec3 smokeColor_{0.78f, 0.80f, 0.86f};

    // Snow globe: a glass sphere over the whole village, standing on a base. The village
    // is lifted by the height of the base so that the base, not the snow, sits on the table.
    bool globe_ = false;
    std::unique_ptr<Shader> globeShader_;
    unsigned int globeVao_ = 0;
    unsigned int globeVbo_ = 0;
    int globeVertexCount_ = 0;
    float globeLift_ = 0.0f;                // metres
    float globeRadius_ = 0.0f;              // metres
    float globeCentreHeight_ = 0.0f;        // metres above the snow
    // True if a point (map x, y and height, in metres) is inside the glass, or there is no globe
    bool insideGlobe(float x, float y, float height, float margin = 0.5f) const;
    glm::vec3 globeTint_{0.80f, 0.90f, 1.0f};
    float globeOpacity_ = 0.04f;
    float globeRim_ = 0.45f;
    float globeHighlight_ = 0.8f;
    void setupGlobe(const YAML::Node& globe);
    void drawGlobe(const glm::mat4& view, const glm::mat4& projection, const glm::mat4& villageToWorld);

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
    void resizeBloomTargets(int width, int height);
    void renderBloom(const glm::mat4& villageToWorld);
};

#endif // MY_CHRISTMAS_SCENE_HPP
