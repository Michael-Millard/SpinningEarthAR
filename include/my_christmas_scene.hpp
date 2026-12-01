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

private:
    struct Instance {
        Model* model;
        glm::mat4 transform;    // model space -> village space
    };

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

    // Returns nullptr (after warning once) if the model's file is missing or unreadable
    Model* getModel(const std::string& name);
    Model* getModelByPath(const std::string& path, const std::string& label);

    void setupMarker(const YAML::Node& marker);
    void buildLayout(const YAML::Node& layout);
    void buildTrack(const YAML::Node& track);
};

#endif // MY_CHRISTMAS_SCENE_HPP
