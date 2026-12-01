#version 330 core
in vec2 vUV;
out vec4 FragColor;

uniform sampler2D uFrame;

uniform vec3 uTint;         // multiplies the feed; (1, 1, 1) leaves it alone
uniform float uSaturation;  // 1 keeps the feed's colours, 0 is greyscale

void main() {
    vec3 color = texture(uFrame, vUV).rgb;
    float luma = dot(color, vec3(0.299, 0.587, 0.114));
    color = mix(vec3(luma), color, uSaturation) * uTint;
    FragColor = vec4(color, 1.0);
}
