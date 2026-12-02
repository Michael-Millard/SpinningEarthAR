#ifndef CHRISTMAS_MODELS_HPP
#define CHRISTMAS_MODELS_HPP

#include <my_model.hpp>

#include <map>
#include <memory>
#include <set>
#include <string>

namespace YAML { class Node; }

namespace christmas {

// Loads each model file once and hands out pointers to it. A file that is missing or
// unreadable is reported once and gives nullptr from then on.
class ModelLibrary {
public:
    // Reads `village_model_dir` and the `models:` table of names from the scene config
    void configure(const YAML::Node& config);

    // By layout name: a name listed under `models:`, or else a generated village asset
    Model* get(const std::string& name);
    Model* getByPath(const std::string& path, const std::string& label);

    size_t loadedCount() const { return models_.size(); }
    size_t missingCount() const { return missingFiles_.size(); }

private:
    std::map<std::string, std::unique_ptr<Model>> models_;  // keyed by file path
    std::map<std::string, std::string> paths_;              // layout name -> file path
    std::set<std::string> missingFiles_;
    std::string villageModelDir_ = "3d_models/christmas/village";
};

} // namespace christmas

#endif // CHRISTMAS_MODELS_HPP
