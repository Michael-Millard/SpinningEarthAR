#ifndef CHRISTMAS_CONFIG_HPP
#define CHRISTMAS_CONFIG_HPP

#include <glm/glm.hpp>
#include <yaml-cpp/yaml.h>

#include <vector>

// Reading settings out of the scene's YAML file, with a fallback for anything left out.
// Included by the .cpp files only, to keep yaml-cpp out of the headers.
namespace christmas {

template <typename T>
T valueOr(const YAML::Node& node, const char* key, const T& fallback) {
    return node[key] ? node[key].as<T>() : fallback;
}

inline glm::vec3 vec3Or(const YAML::Node& node, const char* key, glm::vec3 fallback) {
    if (!node[key]) return fallback;
    auto values = node[key].as<std::vector<float>>();
    return values.size() == 3 ? glm::vec3(values[0], values[1], values[2]) : fallback;
}

inline glm::vec2 vec2Or(const YAML::Node& node, const char* key, glm::vec2 fallback) {
    if (!node[key]) return fallback;
    auto values = node[key].as<std::vector<float>>();
    return values.size() == 2 ? glm::vec2(values[0], values[1]) : fallback;
}

} // namespace christmas

#endif // CHRISTMAS_CONFIG_HPP
