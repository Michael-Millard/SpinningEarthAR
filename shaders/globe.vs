#version 330 core

// The snow globe's glass: a sphere, cut off where it meets the ground.

layout(location = 0) in vec3 aPos;      // village space, cm
layout(location = 1) in vec3 aNormal;   // pointing out of the globe

out vec3 vWorldPos;
out vec3 vNormal;

uniform mat4 model;         // village space -> world
uniform mat4 view;
uniform mat4 projection;

void main() {
    vec4 world = model * vec4(aPos, 1.0);
    vWorldPos = world.xyz;
    vNormal = mat3(model) * aNormal;    // the scale is uniform, so no inverse-transpose needed
    gl_Position = projection * view * world;
}
