#version 330 core

// Village shader: one directional light plus sky/ground ambient, tuned so that
// white snow stays below full brightness and keeps its shading.

out vec4 FragColor;

in vec2 TexCoords;
in vec3 FragPos;
in vec3 Normal;

uniform sampler2D diffuseMap;

uniform vec3 lightDir;      // world space, pointing towards the light
uniform vec3 lightColor;
uniform vec3 skyColor;      // ambient on surfaces facing up
uniform vec3 groundColor;   // ambient on surfaces facing down
uniform vec3 upDir;         // the village's up direction in world space
uniform float lit;          // 1 for ordinary surfaces, 0 for ones that ignore the lighting
uniform float emissive;     // brightness of surfaces that give off their own light (0 for the rest)
// Lamp posts: small warm lights that reach a set distance and fade out smoothly
const int MAX_LAMPS = 32;
uniform int lampCount;
uniform vec3 lampPos[MAX_LAMPS];    // world space
uniform vec3 lampColor;             // colour times strength
uniform float lampRadius;           // world units; no light beyond this

uniform vec3 selfLight;     // extra light on things that carry their own lamps (the sleigh); 0 for the rest

void main()
{
    vec3 color = texture(diffuseMap, TexCoords).rgb;
    vec3 norm = normalize(Normal);

    vec3 ambient = mix(groundColor, skyColor, 0.5 + 0.5 * dot(norm, normalize(upDir)));
    vec3 diffuse = lightColor * max(dot(norm, normalize(lightDir)), 0.0);

    // Lamp light falls off to nothing at lampRadius. Surfaces facing away still catch a
    // little, as if from light bouncing off the snow.
    vec3 lamps = vec3(0.0);
    for (int i = 0; i < lampCount; ++i) {
        vec3 toLamp = lampPos[i] - FragPos;
        float dist = length(toLamp);
        float reach = clamp(1.0 - dist / lampRadius, 0.0, 1.0);
        float facing = 0.35 + 0.65 * max(dot(norm, toLamp / max(dist, 1e-5)), 0.0);
        lamps += lampColor * (reach * reach * facing);
    }

    // Ordinary surface: lit 1, emissive 0. Glowing part: lit 0, emissive > 0.
    // Both 0 draws black, which is how solid objects hide the glow behind them in the bloom pass.
    FragColor = vec4(color * (lit * (ambient + diffuse + selfLight + lamps) + emissive), 1.0);
}
