#ifndef MY_MODEL_HPP
#define MY_MODEL_HPP

#include <glad/glad.h> 
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <stb_image.h>
#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>

#include <my_mesh.hpp>
#include <my_shader.hpp>

#include <string>
#include <fstream>
#include <sstream>
#include <iostream>
#include <map>
#include <vector>
#include <functional>
#include <filesystem>
#include <cstring>
#include <limits>

class Model
{
public:
    // Constructor (expects a filepath to a 3D model)
    Model(std::string const& objPath, const std::string& modelName) {
        modelName_ = modelName;
        loadModel(objPath);
        printModelDetails();
    }

    // False if the file couldn't be read (the error has already been printed)
    bool isLoaded() const { return !meshes_.empty(); }

    const std::vector<Mesh>& meshes() const { return meshes_; }
    std::vector<Mesh>& meshes() { return meshes_; }

    // Axis-aligned bounds of the whole model, in model space
    glm::vec3 boundsMin() const { return boundsMin_; }
    glm::vec3 boundsMax() const { return boundsMax_; }

    // Draw the model (all its meshes)
    void draw(Shader& shader) {
        for (unsigned int i = 0; i < static_cast<unsigned int>(meshes_.size()); i++) {
            meshes_[i].draw(shader);
        }
    }

    // Draw with a per-mesh transform provider (returns a mesh-space transform for a mesh name)
    void drawWithTransforms(Shader& shader, const std::function<glm::mat4(const std::string&)>& getTransform) {
        for (unsigned int i = 0; i < static_cast<unsigned int>(meshes_.size()); i++) {
            const std::string& name = meshes_[i].meshName_;
            glm::mat4 mm = glm::mat4(1.0f);
            if (getTransform) {
                mm = getTransform(name);
            }
            meshes_[i].draw(shader, mm);
        }
    }

private:
    std::string modelName_;
    std::vector<Mesh> meshes_;
    std::vector<Texture> loadedTextures_;
    std::filesystem::path modelDir_;
    glm::vec3 boundsMin_{std::numeric_limits<float>::max()};
    glm::vec3 boundsMax_{std::numeric_limits<float>::lowest()};

    // Textures are shared between models (many models use the same atlas)
    static std::map<std::string, unsigned int>& textureCache() {
        static std::map<std::string, unsigned int> cache;
        return cache;
    }

    static glm::mat4 toGlm(const aiMatrix4x4& m) {
        // Assimp matrices are row-major, glm is column-major
        return glm::mat4(m.a1, m.b1, m.c1, m.d1,
                         m.a2, m.b2, m.c2, m.d2,
                         m.a3, m.b3, m.c3, m.d3,
                         m.a4, m.b4, m.c4, m.d4);
    }

    // Load a 3D model specified by path
    void loadModel(std::string const& path) {
        // Read file
        Assimp::Importer importer;
        const aiScene* scene = importer.ReadFile(path, aiProcess_Triangulate | aiProcess_GenSmoothNormals | aiProcess_FlipUVs | aiProcess_CalcTangentSpace);
        
        // Check for errors
        if (!scene || scene->mFlags & AI_SCENE_FLAGS_INCOMPLETE || !scene->mRootNode) {
            std::cout << "ERROR::ASSIMP:: " << importer.GetErrorString() << std::endl;
            return;
        }

        modelDir_ = std::filesystem::path(path).parent_path();

        // Process ASSIMP's root node recursively
        processNode(scene->mRootNode, scene, glm::mat4(1.0f));
    }

    // Processes a node recursively, accumulating node transforms on the way down.
    // Multi-part models (e.g. FBX files with separate objects) position their parts this way.
    void processNode(aiNode* node, const aiScene* scene, const glm::mat4& parentTransform) {
        glm::mat4 nodeTransform = parentTransform * toGlm(node->mTransformation);

        // Process each mesh located at current node
        for (unsigned int i = 0; i < node->mNumMeshes; i++) {
            aiMesh* mesh = scene->mMeshes[node->mMeshes[i]];
            Mesh processed = processMesh(mesh, scene, nodeTransform);
            processed.nodeName_ = node->mName.C_Str();
            processed.nodeTransform_ = nodeTransform;
            if (processed.meshName_.empty()) {
                processed.meshName_ = processed.nodeName_;
            }
            meshes_.push_back(processed);
        }
        // Recursively process children nodes
        for (unsigned int i = 0; i < node->mNumChildren; i++) {
            processNode(node->mChildren[i], scene, nodeTransform);
        }
    }

    Mesh processMesh(aiMesh* mesh, const aiScene* scene, const glm::mat4& nodeTransform) {
        // Node transform is baked into the vertices so a model is always drawn in one space
        const glm::mat3 normalTransform = glm::transpose(glm::inverse(glm::mat3(nodeTransform)));

        // Data to fill
        std::vector<Vertex> vertices;
        std::vector<unsigned int> indices;
        std::vector<Texture> textures;

        // Loop through mesh's vertices
        for (unsigned int i = 0; i < mesh->mNumVertices; i++) {
            Vertex vertex;
            glm::vec3 vector;

            // Positions
            vector.x = mesh->mVertices[i].x;
            vector.y = mesh->mVertices[i].y;
            vector.z = mesh->mVertices[i].z;
            vertex.position = glm::vec3(nodeTransform * glm::vec4(vector, 1.0f));
            boundsMin_ = glm::min(boundsMin_, vertex.position);
            boundsMax_ = glm::max(boundsMax_, vertex.position);

            // Normals (if it has)
            if (mesh->HasNormals()) {
                vector.x = mesh->mNormals[i].x;
                vector.y = mesh->mNormals[i].y;
                vector.z = mesh->mNormals[i].z;
                vertex.normal = glm::normalize(normalTransform * vector);
            }

            // Texture coords
            if (mesh->mTextureCoords[0]) {
                glm::vec2 vec;
                vec.x = mesh->mTextureCoords[0][i].x;
                vec.y = mesh->mTextureCoords[0][i].y;
                vertex.texCoords = vec;
            } else {
                vertex.texCoords = glm::vec2(0.0f, 0.0f);
            }

            vertices.push_back(vertex);
        }

        // Loop through mesh's faces and retrieve the corresponding vertex indices
        for (unsigned int i = 0; i < mesh->mNumFaces; i++) {
            aiFace face = mesh->mFaces[i];

            // Retrieve all indices of the face and store them in the indices vector
            for (unsigned int j = 0; j < face.mNumIndices; j++) {
                indices.push_back(face.mIndices[j]);
            }
        }

        // Process materials
        aiMaterial* material = scene->mMaterials[mesh->mMaterialIndex];
        
        // Diffuse textures
        std::vector<Texture> diffuseMaps = loadMaterialTextures(material, aiTextureType_DIFFUSE, "diffuseMap");
        if (diffuseMaps.empty()) {
            // PBR-style materials (e.g. FBX files exported from Maya) store their colour map as "base colour"
            diffuseMaps = loadMaterialTextures(material, aiTextureType_BASE_COLOR, "diffuseMap");
        }
        textures.insert(textures.end(), diffuseMaps.begin(), diffuseMaps.end());

        // Normal map textures
        std::vector<Texture> normalMaps = loadMaterialTextures(material, aiTextureType_NORMALS, "normalMap");
        textures.insert(textures.end(), normalMaps.begin(), normalMaps.end());

        // Bump map textures
        std::vector<Texture> bumpMaps = loadMaterialTextures(material, aiTextureType_HEIGHT, "bumpMap");
        textures.insert(textures.end(), bumpMaps.begin(), bumpMaps.end());

        return Mesh(vertices, indices, textures, std::string(mesh->mName.C_Str()));
    }

    // Load materials
    std::vector<Texture> loadMaterialTextures(aiMaterial* mat, aiTextureType type, std::string typeName) {
        std::vector<Texture> textures;
        for (unsigned int i = 0; i < mat->GetTextureCount(type); i++) {
            aiString str;
            mat->GetTexture(type, i, &str);

            // Check if texture already loaded and if so, continue
            bool skip = false;
            for (int j = 0; j < static_cast<int>(loadedTextures_.size()); j++) {
                if (std::strcmp(loadedTextures_[j].path.data(), str.C_Str()) == 0) {
                    textures.push_back(loadedTextures_[j]);
                    skip = true; 
                    break;
                }
            }
            if (!skip) {
                Texture texture;
                texture.id = loadTexture(str.C_Str());
                texture.type = typeName;
                texture.path = str.C_Str();
                textures.push_back(texture);
                loadedTextures_.push_back(texture);
            }
        }
        return textures;
    }

    // Work out where a texture referenced by a model file actually is. Tries the path as
    // written (relative to the working directory, as the bundled .mtl files expect), then
    // relative to the model file (how FBX exporters write it, often with Windows separators).
    std::string resolveTexturePath(const char* texturePath) const {
        std::string normalised(texturePath);
        for (char& c : normalised) {
            if (c == '\\') c = '/';
        }
        const std::filesystem::path asWritten(normalised);
        const std::filesystem::path candidates[] = {
            asWritten,
            modelDir_ / asWritten,
            modelDir_ / asWritten.filename(),
        };
        std::error_code ec;
        for (const auto& candidate : candidates) {
            if (std::filesystem::is_regular_file(candidate, ec)) {
                return candidate.lexically_normal().string();
            }
        }
        return normalised;
    }

    // Load texture
    unsigned int loadTexture(const char* texturePath) {
        const std::string resolvedPath = resolveTexturePath(texturePath);
        auto cached = textureCache().find(resolvedPath);
        if (cached != textureCache().end()) {
            return cached->second;
        }

        unsigned int textureID;
        glGenTextures(1, &textureID);

        stbi_set_flip_vertically_on_load(false);
        int width, height, numChannels;
        unsigned char* data = stbi_load(resolvedPath.c_str(), &width, &height, &numChannels, 0);
        if (data) {
            textureCache()[resolvedPath] = textureID;
            GLenum format = GL_RGB;
            if (numChannels == 1) {
                format = GL_RED;
            } else if (numChannels == 3) {
                format = GL_RGB;
            } else if (numChannels == 4) {
                format = GL_RGBA;
            }

            glBindTexture(GL_TEXTURE_2D, textureID);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1);  // rows of RGB/R data aren't always 4-byte aligned
            glTexImage2D(GL_TEXTURE_2D, 0, format, width, height, 0, format, GL_UNSIGNED_BYTE, data);

            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);

            // Use MIPMAPs for better texture rendering
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glGenerateMipmap(GL_TEXTURE_2D);
        } else {
            std::cout << "Texture failed to load at path: " << texturePath
                      << " (model: " << modelName_ << ")" << std::endl;
        }

        stbi_image_free(data);
        return textureID;
    }

    void printModelDetails() {
        unsigned int totalVertices = 0;
        unsigned int totalTriangles = 0;

        for (const auto& mesh : meshes_) {
            totalVertices += static_cast<unsigned int>(mesh.vertices_.size());
            totalTriangles += static_cast<unsigned int>(mesh.indices_.size()) / 3;
        }

        std::cout << "****************************\n";
        std::cout << "Successfully Loaded Model: " << modelName_ << "\n";
        std::cout << "Model contains " << meshes_.size() << " mesh(es).\n";
        std::cout << "Total vertices: " << totalVertices << "\n";
        std::cout << "Total triangles: " << totalTriangles << "\n";
        if (!meshes_.empty()) {
            glm::vec3 size = boundsMax_ - boundsMin_;
            std::cout << "Size (x, y, z): " << size.x << ", " << size.y << ", " << size.z << "\n";
        }
        std::cout << "****************************\n\n";
    }
};

#endif // MY_MODEL_HPP
