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

void main()
{
    vec3 color = texture(diffuseMap, TexCoords).rgb;
    vec3 norm = normalize(Normal);

    vec3 ambient = mix(groundColor, skyColor, 0.5 + 0.5 * dot(norm, normalize(upDir)));
    vec3 diffuse = lightColor * max(dot(norm, normalize(lightDir)), 0.0);

    FragColor = vec4(color * (ambient + diffuse), 1.0);
}
