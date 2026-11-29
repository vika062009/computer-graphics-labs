#version 450 core

layout(location = 0) in vec3 in_world_position;
layout(location = 1) in vec3 in_world_normal;
layout(location = 2) in vec3 in_uv;

layout(location = 0) out vec4 out_color;

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    vec3 camera_position;
    vec3 directional_light_direction;
    vec3 directional_light_color;
    vec3 ambient_light;
    uint point_light_count;
    uint spot_light_count;
    layout(offset = 144) mat4 light_view_projection;
    layout(offset = 208) mat4 spot_view_projection;
} scene_uniforms;

layout(std140, set = 1, binding = 0) uniform ModelUniform {
    mat4 model;
    vec3 albedo;
    vec3 specular;
    float alpha;
    uint unlit;
} model_uniforms;

layout(set = 1, binding = 1) uniform sampler2D albedo_map;
layout(set = 1, binding = 2) uniform sampler2D specular_map;
layout(set = 1, binding = 3) uniform sampler2D emissive_map;

layout(set = 0, binding = 3) uniform sampler2DShadow sun_shadow_map;
layout(set = 0, binding = 4) uniform sampler2DShadow spot_shadow_map;

layout(push_constant) uniform TextureEffect {
    uint enabled;
    float time;
} effect;

struct PointLight {
    vec3 position;
    vec3 color;
};

struct SpotLight {
    vec3 position;
    vec3 color;
    vec3 direction;
    float angle;
    float outer_angle;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight point_lights[];
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight spot_lights[];
};

vec3 safe_normalize(vec3 value)
{
    float length_squared = dot(value, value);
    if (length_squared < 0.00000001) {
        return vec3(0.0);
    }
    return value * inversesqrt(length_squared);
}

vec3 evaluate_light(vec3 N, vec3 V, vec3 L, vec3 albedo,
                    vec3 ks, vec3 radiance)
{
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return vec3(0.0);

    vec3 H = safe_normalize(L + V);
    float NdotH = max(dot(N, H), 0.0);
    float alpha = max(model_uniforms.alpha, 1.0);

    vec3 diffuse = albedo * NdotL;
    vec3 specular = ks * pow(NdotH, alpha);

    return (diffuse + specular) * NdotL * radiance;
}

vec3 sample_albedo(vec2 uv)
{
    if (effect.enabled == 0u) {
        return texture(albedo_map, uv).rgb;
    }

    float spread = 0.015 * (1.0 - cos(2.0 * effect.time));
    vec2 offset = vec2(spread, 0.0);

    vec3 center = texture(albedo_map, uv).rgb;
    vec3 left   = texture(albedo_map, uv - offset).rgb;
    vec3 right  = texture(albedo_map, uv + offset).rgb;

    vec3 color = 0.5 * center + 0.25 * left + 0.25 * right;

    float gain = 0.65 + 0.35 * cos(6.283185 * uv.y - 1.5 * effect.time);
    return color * gain;
}

float sun_visibility(vec3 world_position)
{
    vec4 clip = scene_uniforms.light_view_projection
              * vec4(world_position, 1.0);

    vec3 ndc = clip.xyz / clip.w;


    vec2 uv = ndc.xy * 0.5 + 0.5;

    if (uv.x < 0.0 || uv.x > 1.0 ||
        uv.y < 0.0 || uv.y > 1.0 ||
        ndc.z < 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }

    return texture(sun_shadow_map, vec3(uv, ndc.z));
}


float spot_visibility(vec3 world_position)
{
    vec4 clip = scene_uniforms.spot_view_projection * vec4(world_position, 1.0);
    if (clip.w <= 0.0) return 1.0;
    vec3 ndc = clip.xyz / clip.w;
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) ||
        ndc.z < 0.0 || ndc.z >= 1.0) return 1.0;
    return texture(spot_shadow_map, vec3(uv, ndc.z));
}

void main()
{
    if (model_uniforms.unlit != 0u) {
        out_color = vec4(model_uniforms.albedo, 1.0);
        return;
    }

    vec2 uv = vec2(in_uv.x / max(in_uv.z, 0.00001), in_uv.y);

    if (effect.enabled != 0u) {
        uv.x += 0.04 * sin(18.0 * uv.y + 2.0 * effect.time);
    }

    vec3 albedo = sample_albedo(uv) * model_uniforms.albedo;
    vec3 ks = texture(specular_map, uv).rgb * model_uniforms.specular;
    vec3 emission = texture(emissive_map, uv).rgb;

    if (effect.enabled == 2u) {
    albedo = model_uniforms.albedo;
    ks = vec3(0.0);
    emission = vec3(0.0);
    }

    vec3 N = safe_normalize(in_world_normal);
    vec3 V = safe_normalize(scene_uniforms.camera_position - in_world_position);
    vec3 result = albedo * scene_uniforms.ambient_light;

    vec3 L = safe_normalize(-scene_uniforms.directional_light_direction);
    float visibility = sun_visibility(in_world_position);
    result += visibility * evaluate_light(
        N, V, L, albedo, ks, scene_uniforms.directional_light_color
    );

    uint point_count = min(scene_uniforms.point_light_count,
                           uint(point_lights.length()));

    for (uint i = 0u; i < point_count; ++i) {
        PointLight light = point_lights[i];
        vec3 to_light = light.position - in_world_position;
        float distance_squared = dot(to_light, to_light);
        vec3 radiance = light.color / max(distance_squared, 0.0001);

        result += evaluate_light(N, V, safe_normalize(to_light),
                                 albedo, ks, radiance);
    }

    uint spot_count = min(scene_uniforms.spot_light_count,
                          uint(spot_lights.length()));

    for (uint i = 0u; i < spot_count; ++i) {
        SpotLight light = spot_lights[i];
        if (dot(light.direction, light.direction) < 0.00000001) continue;

        vec3 to_light = light.position - in_world_position;
        float distance_squared = dot(to_light, to_light);
        vec3 spot_L = safe_normalize(to_light);
        float cos_angle = dot(safe_normalize(light.direction), -spot_L);

        float cone_factor;
        if (light.angle > light.outer_angle) {
            cone_factor = smoothstep(light.outer_angle, light.angle, cos_angle);
        } else {
            cone_factor = step(light.outer_angle, cos_angle);
        }

        vec3 radiance = light.color * cone_factor / max(distance_squared, 0.0001);
        if (i == 0u) radiance *= spot_visibility(in_world_position);
        result += evaluate_light(N, V, spot_L, albedo, ks, radiance);
    }

    out_color = vec4(result + emission, 1.0);
}