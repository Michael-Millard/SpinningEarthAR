#ifndef CHRISTMAS_BIG_TREE_HPP
#define CHRISTMAS_BIG_TREE_HPP

#include <christmas/common.hpp>

#include <set>
#include <vector>

namespace YAML { class Node; }

namespace christmas {

class LightString;
class ModelLibrary;

// The big decorated tree in the plaza: its star glows, and the string of lights in its
// model is split into separate bulbs that blink through the same patterns as the pines.
class BigTree {
public:
    // Finds the star and the string of lights in the tree's model by part name, and breaks
    // the string up into its separate bulbs. `instances` says where the trees stand.
    void setup(const YAML::Node& tree, ModelLibrary& models, const std::vector<Instance>& instances);

    // Parts of the model that update() draws, which the static layout must therefore skip
    const std::set<const Mesh*>& hiddenMeshes() const { return hiddenMeshes_; }

    // Adds this moment's star, wire and bulbs to `out`
    void update(float time, const LightString& string, std::vector<DrawItem>& out);

private:
    std::set<const Mesh*> hiddenMeshes_;
    std::vector<Mesh> bulbs_;           // one mesh per bulb, ordered from the bottom of the tree up
    std::vector<Mesh> wires_;           // the rest of the lights part (the wire)
    std::vector<Mesh*> star_;
    std::vector<glm::mat4> transforms_; // one per placed tree
    float bulbBrightness_ = 1.5f;
    float starBrightness_ = 1.3f;
    float starPulse_ = 0.15f;
};

} // namespace christmas

#endif // CHRISTMAS_BIG_TREE_HPP
