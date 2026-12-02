#include <christmas/track.hpp>

#include <christmas/config.hpp>
#include <christmas/models.hpp>

#include <cmath>
#include <iostream>
#include <map>
#include <string>

namespace christmas {

void Track::setup(const YAML::Node& track, ModelLibrary& models, std::vector<Instance>& instances) {
    struct Piece { std::string path; glm::vec2 end{0.0f}; float heading = 0.0f; };
    path_.clear();
    length_ = 0.0f;
    struct Placed { const Piece* piece; glm::vec3 pos; float heading; };

    std::map<std::string, Piece> pieces;
    for (const auto& entry : track["pieces"]) {
        Piece piece;
        piece.path = entry.second["path"].as<std::string>();
        piece.end = vec2Or(entry.second, "end", glm::vec2(0.0f));
        piece.heading = valueOr(entry.second, "heading", 0.0f);
        pieces[entry.first.as<std::string>()] = piece;
    }

    // Walk the sequence in the kit's own units, starting at the origin
    std::vector<Placed> placed;
    glm::vec3 pos(0.0f);
    float heading = 0.0f;
    for (const auto& step : track["sequence"]) {
        const std::string name = step.as<std::string>();
        auto found = pieces.find(name);
        if (found == pieces.end()) {
            std::cout << "Christmas scene: unknown track piece '" << name << "' in sequence" << std::endl;
            continue;
        }
        const Piece& piece = found->second;
        placed.push_back({&piece, pos, heading});

        // The same piece as a stretch of path: a straight, or an arc that turns through
        // `heading` degrees and spans the chord from the piece's start to its end
        Segment segment;
        segment.start = pos;
        segment.heading = heading;
        segment.startDistance = length_;
        const float chord = glm::length(piece.end);
        const float turn = glm::radians(piece.heading);
        if (std::fabs(turn) < 1e-4f) {
            segment.length = chord;
        } else {
            segment.radius = chord / (2.0f * std::sin(turn * 0.5f));
            segment.length = segment.radius * turn;
        }
        path_.push_back(segment);
        length_ += segment.length;
        // A heading of h points along (cos h, 0, sin h), which is a rotation of -h about Y
        pos += glm::vec3(rotateY(-heading) * glm::vec4(piece.end.x, 0.0f, piece.end.y, 0.0f));
        heading += piece.heading;
    }
    if (placed.empty()) return;

    const float gap = glm::length(pos);
    const float turned = std::fmod(std::fabs(heading), 360.0f);
    if (gap > 1.0f || (turned > 0.5f && turned < 359.5f)) {
        std::cout << "Christmas scene: track doesn't close into a loop (gap " << gap
                  << " cm, heading off by " << turned << " deg)" << std::endl;
    }

    // Centre the loop on its joints, then scale it up and drop it into the village
    glm::vec3 centroid(0.0f);
    for (const Placed& p : placed) centroid += p.pos;
    centroid /= static_cast<float>(placed.size());

    const float scale = valueOr(track, "scale", 1.0f);
    const glm::vec2 centre = vec2Or(track, "centre", glm::vec2(0.0f));
    toVillage_ = glm::translate(glm::mat4(1.0f), mapToVillage(centre.x, centre.y, valueOr(track, "height", 0.0f)))
        * rotateY(valueOr(track, "rot", 0.0f))
        * glm::scale(glm::mat4(1.0f), glm::vec3(scale))
        * glm::translate(glm::mat4(1.0f), -centroid);

    for (const Placed& p : placed) {
        Model* model = models.getByPath(p.piece->path, "Track piece");
        if (!model) continue;
        instances.push_back({model, toVillage_ * glm::translate(glm::mat4(1.0f), p.pos) * rotateY(-p.heading)});
    }
}

float Track::pieceMiddle(size_t index) const {
    return path_[index].startDistance + path_[index].length * 0.5f;
}

void Track::sample(float distance, glm::vec3& position, float& headingDeg) const {
    position = glm::vec3(0.0f);
    headingDeg = 0.0f;
    if (empty()) return;

    distance = std::fmod(distance, length_);
    if (distance < 0.0f) distance += length_;

    const Segment* segment = &path_.back();
    for (const Segment& candidate : path_) {
        if (distance < candidate.startDistance + candidate.length) {
            segment = &candidate;
            break;
        }
    }
    const float along = distance - segment->startDistance;

    glm::vec3 local(along, 0.0f, 0.0f);
    float turned = 0.0f;
    if (segment->radius != 0.0f) {
        turned = along / segment->radius;   // radians, signed like the radius
        local = glm::vec3(segment->radius * std::sin(turned), 0.0f, segment->radius * (1.0f - std::cos(turned)));
    }
    position = segment->start + glm::vec3(rotateY(-segment->heading) * glm::vec4(local, 0.0f));
    headingDeg = segment->heading + glm::degrees(turned);
}

} // namespace christmas
