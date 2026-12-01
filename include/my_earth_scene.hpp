#ifndef MY_EARTH_SCENE_HPP
#define MY_EARTH_SCENE_HPP

#include <my_cli.hpp>
#include <my_model.hpp>
#include <my_scene.hpp>
#include <my_shader.hpp>

// Spinning Earth with four orbiting Spitfires and a moon
class EarthScene : public Scene {
public:
    explicit EarthScene(const CLIOptions& options);

    const char* name() const override { return "earth"; }
    void render(const FrameContext& frame) override;

private:
    CLIOptions options_;
    Shader shader_;
    Model earthModel_;
    Model moonModel_;
    Model spitfireModel_;
    float yRot_ = 0.0f;     // Earth's spin, degrees
};

#endif // MY_EARTH_SCENE_HPP
