#version 450

layout(location = 0) in vec3 in_position;

layout(std140, set = 0, binding = 0) uniform ShadowScene {
    layout(offset = 144) mat4 lightVP;
    layout(offset = 208) mat4 spotVP;
} scene;

layout(std140, set = 1, binding = 0) uniform ShadowModel {
    mat4 model;
} obj;

void main()
{
    mat4 vp = (gl_InstanceIndex == 0) ? scene.lightVP : scene.spotVP;
    gl_Position = vp * obj.model * vec4(in_position, 1.0);
}