#version 330 core

// A soft round dot: opaque in the middle, fading to nothing at the edge of the quad.

in vec2 vUV;
in vec4 vColor;
out vec4 FragColor;

uniform float softness;     // 0 = hard-edged disc, 1 = fades all the way from the centre

void main() {
    float r = length(vUV);
    float alpha = 1.0 - smoothstep(1.0 - softness, 1.0, r);
    if (alpha <= 0.0) discard;
    FragColor = vec4(vColor.rgb, vColor.a * alpha);
}
