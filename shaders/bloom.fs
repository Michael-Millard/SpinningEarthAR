#version 330 core

// Blurs a texture along one direction (9-tap Gaussian using 5 bilinear samples).
// With texelStep = (0, 0) it is a plain copy, which is how the result is added to the screen.

in vec2 vUV;
out vec4 FragColor;

uniform sampler2D image;
uniform vec2 texelStep;     // one texel along the blur direction, times the blur spread
uniform float gain;

void main() {
    vec3 sum = texture(image, vUV).rgb * 0.2270270270;
    sum += texture(image, vUV + texelStep * 1.3846153846).rgb * 0.3162162162;
    sum += texture(image, vUV - texelStep * 1.3846153846).rgb * 0.3162162162;
    sum += texture(image, vUV + texelStep * 3.2307692308).rgb * 0.0702702703;
    sum += texture(image, vUV - texelStep * 3.2307692308).rgb * 0.0702702703;
    FragColor = vec4(sum * gain, 1.0);
}
