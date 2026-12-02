#include <christmas/big_tree.hpp>

#include <christmas/config.hpp>
#include <christmas/fairy_lights.hpp>
#include <christmas/models.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <string>
#include <tuple>

namespace christmas {

void BigTree::setup(const YAML::Node& tree, ModelLibrary& models, const std::vector<Instance>& instances) {
    Model* model = models.get(valueOr(tree, "model", std::string("christmas_tree")));
    if (!model) return;
    const std::string starName = valueOr(tree, "star", std::string("Star"));
    const std::string lightsName = valueOr(tree, "lights", std::string("Lights"));
    bulbBrightness_ = valueOr(tree, "brightness", bulbBrightness_);
    starBrightness_ = valueOr(tree, "star_brightness", starBrightness_);
    starPulse_ = valueOr(tree, "star_pulse", starPulse_);

    for (const Instance& instance : instances) {
        if (instance.model == model) transforms_.push_back(instance.transform);
    }
    if (transforms_.empty()) return;

    struct Piece { std::vector<Vertex> vertices; std::vector<unsigned int> indices; float height = 0.0f; };
    std::vector<Piece> bulbs;
    for (Mesh& mesh : model->meshes()) {
        const std::string& name = mesh.nodeName_.empty() ? mesh.meshName_ : mesh.nodeName_;
        if (!starName.empty() && name.find(starName) != std::string::npos) {
            hiddenMeshes_.insert(&mesh);
            star_.push_back(&mesh);
            continue;
        }
        if (lightsName.empty() || name.find(lightsName) == std::string::npos) continue;
        hiddenMeshes_.insert(&mesh);

        // Triangles that share a corner belong to the same piece. Corners are matched by
        // position, because the file repeats a vertex wherever its normal or UV differs.
        std::map<std::tuple<int, int, int>, int> byPosition;
        std::vector<int> corner(mesh.vertices_.size());
        std::vector<int> parent;
        for (size_t i = 0; i < mesh.vertices_.size(); ++i) {
            const glm::vec3& p = mesh.vertices_[i].position;
            const auto key = std::make_tuple(static_cast<int>(std::lround(p.x * 100.0f)),
                static_cast<int>(std::lround(p.y * 100.0f)), static_cast<int>(std::lround(p.z * 100.0f)));
            auto inserted = byPosition.emplace(key, static_cast<int>(parent.size()));
            if (inserted.second) parent.push_back(static_cast<int>(parent.size()));
            corner[i] = inserted.first->second;
        }
        auto root = [&parent](int a) {
            while (parent[a] != a) {
                parent[a] = parent[parent[a]];
                a = parent[a];
            }
            return a;
        };
        for (size_t i = 0; i + 2 < mesh.indices_.size(); i += 3) {
            const int a = root(corner[mesh.indices_[i]]);
            for (int k = 1; k < 3; ++k) {
                const int b = root(corner[mesh.indices_[i + k]]);
                if (a != b) parent[b] = a;
            }
        }

        // Gather each piece's triangles into a mesh of its own
        std::map<int, Piece> pieces;
        std::map<int, std::map<unsigned int, unsigned int>> remap;
        for (size_t i = 0; i < mesh.indices_.size(); ++i) {
            const unsigned int index = mesh.indices_[i];
            const int id = root(corner[index]);
            Piece& piece = pieces[id];
            auto inserted = remap[id].emplace(index, static_cast<unsigned int>(piece.vertices.size()));
            if (inserted.second) piece.vertices.push_back(mesh.vertices_[index]);
            piece.indices.push_back(inserted.first->second);
        }

        // The bulbs are all the same size; anything much bigger is the wire they hang on
        std::vector<size_t> sizes;
        for (const auto& entry : pieces) sizes.push_back(entry.second.indices.size());
        std::sort(sizes.begin(), sizes.end());
        const size_t typical = sizes.empty() ? 0 : sizes[sizes.size() / 2];
        for (auto& entry : pieces) {
            Piece& piece = entry.second;
            if (piece.indices.size() > typical * 3) {
                wires_.emplace_back(piece.vertices, piece.indices, mesh.textures_, name + "_wire");
                continue;
            }
            for (const Vertex& v : piece.vertices) piece.height += v.position.y;
            piece.height /= static_cast<float>(piece.vertices.size());
            bulbs.push_back(std::move(piece));
        }
        // All bulb meshes share the string's texture
        std::sort(bulbs.begin(), bulbs.end(), [](const Piece& a, const Piece& b) { return a.height < b.height; });
        for (const Piece& piece : bulbs) {
            bulbs_.emplace_back(piece.vertices, piece.indices, mesh.textures_, name + "_bulb");
        }
        bulbs.clear();
    }
    std::cout << "Christmas scene: big tree has " << bulbs_.size() << " bulbs and "
              << star_.size() << " star part(s)." << std::endl;
}

void BigTree::update(float time, const LightString& string, std::vector<DrawItem>& out) {
    for (size_t t = 0; t < transforms_.size(); ++t) {
        const glm::mat4& treeToVillage = transforms_[t];
        const float star = starBrightness_ * (1.0f + starPulse_ * std::sin(time * 2.0f));
        for (Mesh* mesh : star_) {
            out.push_back({mesh, treeToVillage, glm::mat4(1.0f), star});
        }
        for (Mesh& wire : wires_) {
            out.push_back({&wire, treeToVillage, glm::mat4(1.0f)});
        }
        // Out of step with the pines, and with any other big tree
        const float treeTime = time + 1.3f + 3.1f * static_cast<float>(t);
        for (size_t i = 0; i < bulbs_.size(); ++i) {
            // A bulb that is off is drawn as an ordinary unlit-looking object: emissive 0
            const float level = string.level(static_cast<int>(i), treeTime);
            out.push_back({&bulbs_[i], treeToVillage, glm::mat4(1.0f), level * bulbBrightness_, true});
        }
    }
}

} // namespace christmas
