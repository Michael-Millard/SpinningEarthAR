#version 330 core

// One aurora curtain: a flat grid bent into a wavy arc in the sky. The grid's vertices
// only carry (u, v): u runs along the curtain, v from its lower edge to its top.

layout(location = 0) in vec2 aUV;

out vec2 vUV;

uniform mat4 model;         // village space (cm) -> world
uniform mat4 view;
uniform mat4 projection;

uniform float time;
uniform float phase;        // makes each curtain move differently
uniform vec2 centre;        // village-space x, z of the arc's centre (cm)
uniform float radius;       // cm
uniform vec2 angles;        // radians at u = 0 and u = 1; 0 is east, increasing anticlockwise from above
uniform float baseHeight;   // cm
uniform float height;       // cm

void main() {
    vUV = aUV;
    float u = aUV.x;

    // Slow folds along the curtain, drifting with time
    float fold = 0.11 * sin(u * 9.0 + time * 0.35 + phase)
               + 0.05 * sin(u * 23.0 - time * 0.50 + phase * 2.3);
    float r = radius * (1.0 + fold);
    float angle = mix(angles.x, angles.y, u);
    float lift = 0.08 * height * sin(u * 14.0 + time * 0.6 + phase * 1.7);

    vec3 position = vec3(centre.x + r * cos(angle),
                         baseHeight + lift + aUV.y * height,
                         centre.y - r * sin(angle));
    gl_Position = projection * view * model * vec4(position, 1.0);
}
