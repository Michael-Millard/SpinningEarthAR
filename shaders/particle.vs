#version 330 core

// Camera-facing particles (snowflakes, smoke puffs). The quads are built on the CPU in
// world space, so this only has to project them.

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aUV;       // -1..1 across the quad
layout(location = 2) in vec4 aColor;

out vec2 vUV;
out vec4 vColor;

uniform mat4 view;
uniform mat4 projection;

void main() {
    vUV = aUV;
    vColor = aColor;
    gl_Position = projection * view * vec4(aPos, 1.0);
}
