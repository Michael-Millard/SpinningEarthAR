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
    };
    std::vector<TrainCar> trainCars_;
    float trainSpeed_ = 0.0f;       // kit cm per second along the loop
    float trainStart_ = 0.0f;       // kit cm along the loop at time 0
    float trainDirection_ = 1.0f;   // -1 runs the loop the other way
    float railTop_ = 9.0f;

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

    enum class Pass { Colour, GlowOnly };
    void drawInstances(const glm::mat4& villageToWorld, Pass pass);
    void resizeBloomTargets(int width, int height);
    void renderBloom(const glm::mat4& villageToWorld);
};

#endif // MY_CHRISTMAS_SCENE_HPP
