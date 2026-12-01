#version 330 core

// Aurora curtain: green along the bright lower edge, fading up into violet, broken into
// vertical rays that shimmer and drift. Drawn with additive blending.

in vec2 vUV;
out vec4 FragColor;

uniform float time;
uniform float phase;
uniform float strength;
uniform vec3 lowColor;
uniform vec3 highColor;

void main() {
    float u = vUV.x;
    float v = vUV.y;

    // Bright just above the lower edge, long soft fade upwards
    float profile = smoothstep(0.0, 0.07, v) * pow(1.0 - v, 1.7);

    // Fine rays whose spacing wanders, on top of broader bright and dim patches
    float rays = 0.60 + 0.40 * sin(u * 140.0 + 5.0 * sin(u * 17.0 + time * 0.40 + phase) + time * 0.9);
    float patches = 0.55 + 0.45 * sin(u * 11.0 - time * 0.25 + phase * 3.1);

    // Fade out towards both ends of the curtain
    float ends = smoothstep(0.0, 0.15, u) * (1.0 - smoothstep(0.85, 1.0, u));

    vec3 color = mix(lowColor, highColor, smoothstep(0.15, 0.9, v));
    FragColor = vec4(color * profile * rays * patches * ends * strength, 1.0);
}
