#version 330 core

// Camera-facing particles (snowflakes, smoke puffs, fairy lights). The quads are built on
// the CPU in world space, so this mostly just projects them.
//
// A dot much smaller than a pixel flickers as it moves, because it is either drawn or
// missed entirely. So a dot that would be under `minPixels` across is drawn that size
// instead, and made fainter by as much as it was made bigger, which keeps it steady
// without making it look any brighter.

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aUV;       // -1..1 across the quad; (0, 0) for shapes that aren't dots
layout(location = 2) in vec4 aColor;
layout(location = 3) in vec3 aCentre;   // middle of the dot this corner belongs to

out vec2 vUV;
out vec4 vColor;

uniform mat4 view;
uniform mat4 projection;
uniform vec2 viewportSize;      // pixels
uniform float minPixels;        // smallest a dot may be drawn, across; 0 turns this off

void main() {
    vUV = aUV;
    vColor = aColor;
    vec4 clip = projection * view * vec4(aPos, 1.0);

    if (minPixels > 0.0 && aUV != vec2(0.0)) {
        vec4 centre = projection * view * vec4(aCentre, 1.0);
        if (centre.w > 0.0 && clip.w > 0.0) {
            // From the dot's middle to this corner, on screen. The corner is diagonal, so
            // the dot's width is the length of this times the square root of 2.
            vec2 toCorner = clip.xy / clip.w - centre.xy / centre.w;
            float across = length(toCorner * 0.5 * viewportSize) * 1.41421356;
            if (across > 1e-5 && across < minPixels) {
                float grow = minPixels / across;
                clip = vec4((centre.xy / centre.w + toCorner * grow) * centre.w, centre.z, centre.w);
                vColor.a /= grow * grow;
            }
        }
    }
    gl_Position = clip;
}
