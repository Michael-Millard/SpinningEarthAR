#ifndef MY_BG_QUAD_HPP
#define MY_BG_QUAD_HPP

#include <glad/glad.h>
#include <glm/glm.hpp>
#include <my_shader.hpp>
#include <opencv2/opencv.hpp>

class BackgroundQuad {
public:
    BackgroundQuad(const std::string& vertexShaderPath, const std::string& fragmentShaderPath);
    ~BackgroundQuad();

    void initialize();
    void updateTexture(const cv::Mat& frame);
    // The tint multiplies the webcam feed and saturation fades its colours (1 = unchanged)
    void render(const glm::vec3& tint = glm::vec3(1.0f), float saturation = 1.0f);

private:
    Shader bgShader_;
    GLuint bgVAO_, bgVBO_, webcamTex_;
    int camW_, camH_;
    GLenum internalFormat_, dataFormat_;
};

#endif
