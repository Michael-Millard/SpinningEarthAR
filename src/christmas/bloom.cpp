#include <christmas/bloom.hpp>

#include <christmas/config.hpp>

#include <algorithm>
#include <iostream>
#include <string>

namespace christmas {

Bloom::~Bloom() {
    glDeleteFramebuffers(2, fbo_);
    glDeleteTextures(2, tex_);
    glDeleteRenderbuffers(1, &depth_);
    glDeleteVertexArrays(1, &fullscreenVao_);
}

void Bloom::configure(const YAML::Node& config) {
    strength_ = valueOr(config, "bloom_strength", strength_);
    spread_ = valueOr(config, "bloom_spread", spread_);
    passes_ = std::max(1, valueOr(config, "bloom_passes", passes_));
    if (strength_ > 0.0f) {
        shader_ = std::make_unique<Shader>(
            valueOr(config, "bloom_vertex_shader_path", std::string("shaders/fullscreen.vs")).c_str(),
            valueOr(config, "bloom_fragment_shader_path", std::string("shaders/bloom.fs")).c_str());
        glGenVertexArrays(1, &fullscreenVao_);
    }
}

void Bloom::resizeTargets(int width, int height) {
    if (width == width_ && height == height_) return;
    width_ = width;
    height_ = height;

    if (!fbo_[0]) {
        glGenFramebuffers(2, fbo_);
        glGenTextures(2, tex_);
        glGenRenderbuffers(1, &depth_);
    }
    glBindRenderbuffer(GL_RENDERBUFFER, depth_);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width, height);
    glBindRenderbuffer(GL_RENDERBUFFER, 0);

    for (int i = 0; i < 2; ++i) {
        glBindTexture(GL_TEXTURE_2D, tex_[i]);
        // Floating point, so glow brighter than 1 survives until it is added to the screen
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB16F, width, height, 0, GL_RGB, GL_FLOAT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        glBindFramebuffer(GL_FRAMEBUFFER, fbo_[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex_[i], 0);
        if (i == 0) {
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth_);
        }
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            std::cout << "Christmas scene: bloom framebuffer " << i << " is incomplete; halo disabled" << std::endl;
            strength_ = 0.0f;
        }
    }
    glBindTexture(GL_TEXTURE_2D, 0);
}

void Bloom::render(const std::function<void()>& drawGlow) {
    if (!enabled()) return;
    GLint viewport[4];
    GLint screenFbo = 0;
    glGetIntegerv(GL_VIEWPORT, viewport);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &screenFbo);

    const int kDownscale = 4;
    resizeTargets(std::max(1, viewport[2] / kDownscale), std::max(1, viewport[3] / kDownscale));
    if (strength_ <= 0.0f) {
        glBindFramebuffer(GL_FRAMEBUFFER, screenFbo);
        return;
    }

    // 1. Glowing parts only, hidden where something solid is in front
    glBindFramebuffer(GL_FRAMEBUFFER, fbo_[0]);
    glViewport(0, 0, width_, height_);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    drawGlow();

    // 2. Blur, alternating horizontal and vertical between the two targets
    glDisable(GL_DEPTH_TEST);
    shader_->use();
    shader_->setInt("image", 0);
    shader_->setFloat("gain", 1.0f);
    glActiveTexture(GL_TEXTURE0);
    glBindVertexArray(fullscreenVao_);
    for (int pass = 0; pass < passes_; ++pass) {
        // Later passes reach further, which gives a wide, soft falloff
        const float reach = spread_ * static_cast<float>(pass + 1);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo_[1]);
        glBindTexture(GL_TEXTURE_2D, tex_[0]);
        shader_->setVec2("texelStep", reach / width_, 0.0f);
        glDrawArrays(GL_TRIANGLES, 0, 3);

        glBindFramebuffer(GL_FRAMEBUFFER, fbo_[0]);
        glBindTexture(GL_TEXTURE_2D, tex_[1]);
        shader_->setVec2("texelStep", 0.0f, reach / height_);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }

    // 3. Add the blurred glow over the frame
    glBindFramebuffer(GL_FRAMEBUFFER, screenFbo);
    glViewport(viewport[0], viewport[1], viewport[2], viewport[3]);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glBindTexture(GL_TEXTURE_2D, tex_[0]);
    shader_->setVec2("texelStep", 0.0f, 0.0f);
    shader_->setFloat("gain", strength_);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);
    glBindVertexArray(0);
    glBindTexture(GL_TEXTURE_2D, 0);
}

} // namespace christmas
