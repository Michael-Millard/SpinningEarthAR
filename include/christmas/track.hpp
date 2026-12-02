#ifndef CHRISTMAS_TRACK_HPP
#define CHRISTMAS_TRACK_HPP

#include <christmas/common.hpp>

#include <vector>

namespace YAML { class Node; }

namespace christmas {

class ModelLibrary;

// The railway: track pieces laid end to end into a loop, kept both as models to draw and
// as a path (a chain of straights and arcs), so that a distance along the loop can be
// turned into a position and heading.
//
// The path is in the track kit's own space (cm); toVillage() takes that to village space.
class Track {
public:
    // Lays the pieces listed in `track: sequence` and adds their models to `instances`.
    // Each piece starts at its own origin heading along +X and says where it ends (`end`
    // in cm, `heading` change in degrees, positive turning towards +Z), which is the
    // connection data the WillowBoxArt track kit ships with.
    void setup(const YAML::Node& track, ModelLibrary& models, std::vector<Instance>& instances);

    bool empty() const { return path_.empty() || length_ <= 0.0f; }
    size_t pieceCount() const { return path_.size(); }
    // Distance along the loop to the middle of a piece, by its place in the sequence
    float pieceMiddle(size_t index) const;

    // Where the loop is, `distance` cm along it (wraps round)
    void sample(float distance, glm::vec3& position, float& headingDeg) const;

    const glm::mat4& toVillage() const { return toVillage_; }
    // How much the kit has been scaled up to fit the village
    float scale() const { return glm::length(glm::vec3(toVillage_[0])); }

private:
    struct Segment {
        glm::vec3 start{0.0f};
        float heading = 0.0f;       // degrees at the start; h points along (cos h, 0, sin h)
        float length = 0.0f;
        float radius = 0.0f;        // 0 for a straight; positive turns towards +Z
        float startDistance = 0.0f; // distance along the loop where this segment begins
    };
    std::vector<Segment> path_;
    float length_ = 0.0f;
    glm::mat4 toVillage_{1.0f};
};

} // namespace christmas

#endif // CHRISTMAS_TRACK_HPP
