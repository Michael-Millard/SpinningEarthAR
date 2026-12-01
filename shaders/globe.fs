#version 330 core

// Glass: almost invisible where you look straight through it, brighter towards the
// edge of the sphere, with a couple of soft reflections of imaginary room lights.

in vec3 vWorldPos;
in vec3 vNormal;
out vec4 FragColor;

uniform vec3 cameraPos;
uniform vec3 tint;
uniform float opacity;      // looking straight through
uniform float rim;          // extra opacity at the very edge
uniform float highlight;    // strength of the reflections
uniform vec3 lightA;        // directions towards two lights, world space
uniform vec3 lightB;

void main() {
    vec3 n = normalize(vNormal);
    vec3 toCamera = normalize(cameraPos - vWorldPos);
    float facing = dot(n, toCamera);
    bool nearSide = facing > 0.0;
    if (!nearSide) n = -n;      // the far wall, seen from inside

    float edge = pow(1.0 - abs(facing), 3.0);
    float alpha = opacity + rim * edge;
    vec3 color = tint;

    // Reflections only on the wall nearest the camera: a tight glint and a broad sheen each
    if (nearSide) {
        float glintA = pow(max(dot(reflect(-normalize(lightA), n), toCamera), 0.0), 90.0);
        float sheenA = pow(max(dot(reflect(-normalize(lightA), n), toCamera), 0.0), 10.0);
        float glintB = pow(max(dot(reflect(-normalize(lightB), n), toCamera), 0.0), 60.0);
        float shine = highlight * (glintA + 0.6 * glintB + 0.12 * sheenA);
        color = mix(color, vec3(1.0), clamp(shine, 0.0, 1.0));
        alpha += shine;
    }
    FragColor = vec4(color, clamp(alpha, 0.0, 0.9));
}
