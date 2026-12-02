#include <christmas/models.hpp>

#include <christmas/config.hpp>

#include <filesystem>
#include <iostream>

namespace christmas {

void ModelLibrary::configure(const YAML::Node& config) {
    villageModelDir_ = valueOr(config, "village_model_dir", villageModelDir_);
    if (config["models"]) {
        for (const auto& entry : config["models"]) {
            paths_[entry.first.as<std::string>()] = entry.second.as<std::string>();
        }
    }
}

Model* ModelLibrary::get(const std::string& name) {
    auto named = paths_.find(name);
    // Names without an entry under `models:` are generated village assets
    const std::string path = named != paths_.end()
        ? named->second
        : villageModelDir_ + "/" + name + ".obj";
    return getByPath(path, name);
}

Model* ModelLibrary::getByPath(const std::string& path, const std::string& label) {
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

} // namespace christmas
