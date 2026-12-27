// Tutorial 6: a complete graphics pipeline, from data to picture, written as kernels. See 6_graphics.md
//     tutorialGraphics                 live. drag to turn, scroll to zoom, 1 to 4 show the result of a stage
//     tutorialGraphics pictures        saves the result of every stage to a folder, without a window
#include "smartCuda_lib/smartCuda_window.h"
#include <string>

// a little 3D math
smartAnywhere float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
smartAnywhere float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
smartAnywhere float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
smartAnywhere float3 unit(float3 a) { return a * (1 / sqrtf(dot(a, a))); }

const float nothing = -1; // the distance of a pixel that shows the sky

// ---- stage 1: the data. the height of the land, for x and z from -1 to 1
smartCompute makeLand(smartView<float> land, float time)
{
	smartSize i = smartX(), j = smartY();
	if (i >= land.sizeX() || j >= land.sizeY()) return;
	float x = 2.0f * i / (land.sizeX() - 1) - 1, z = 2.0f * j / (land.sizeY() - 1) - 1, height = 0, size = 0.16f, wave = 2.5f;
	for (int k = 0; k < 5; k++) // hills, with smaller hills on top
	{
		height += size * sinf(x * wave + 1.7f * k + time) * cosf(z * wave * 1.1f + 2.3f * k);
		float turned = 0.8f * x - 0.6f * z;
		z = 0.6f * x + 0.8f * z; x = turned;
		size *= 0.5f; wave *= 1.9f;
	}
	land(i, j) = height;
}

smartAnywhere float heightAt(const smartView<const float> &land, float x, float z)
{
	float u = (x + 1) * 0.5f * (land.sizeX() - 1), v = (z + 1) * 0.5f * (land.sizeY() - 1);
	smartSize i = (smartSize)u, j = (smartSize)v;
	i = i < 0 ? 0 : i > land.sizeX() - 2 ? land.sizeX() - 2 : i;
	j = j < 0 ? 0 : j > land.sizeY() - 2 ? land.sizeY() - 2 : j;
	u -= i; v -= j;
	return (1 - v) * ((1 - u) * land(i, j) + u * land(i + 1, j)) + v * ((1 - u) * land(i, j + 1) + u * land(i + 1, j + 1));
}

// ---- stage 2: the camera. which way does each pixel look?
struct Eye
{
	float3 position, right, up, forward;
	smartAnywhere float3 ray(smartSize i, smartSize j, smartSize w, smartSize h) const
	{
		float x = (i + 0.5f - w * 0.5f) / h * 0.8f, y = (h * 0.5f - j - 0.5f) / h * 0.8f;
		return unit(forward + right * x + up * y);
	}
};
static Eye lookFrom(float yaw, float pitch, float distance)
{
	Eye e;
	float3 back = make_float3(sinf(yaw) * cosf(pitch), sinf(pitch), cosf(yaw) * cosf(pitch));
	e.position = back * distance;
	e.forward = back * -1;
	e.right = make_float3(cosf(yaw), 0, -sinf(yaw));
	e.up = make_float3(-sinf(yaw) * sinf(pitch), cosf(pitch), -cosf(yaw) * sinf(pitch));
	return e;
}

// ---- stage 3: what does each pixel see? walks along the ray until it is under the land
const float bottom = -0.35f;

smartAnywhere void cut(float from, float along, float &start, float &end) // the part of the ray between -1 and 1
{
	if (fabsf(along) < 1e-6f) { if (fabsf(from) > 1) end = -1; return; }
	float a = (-1 - from) / along, b = (1 - from) / along;
	start = fmaxf(start, fminf(a, b));
	end = fminf(end, fmaxf(a, b));
}
smartAnywhere float walk(const smartView<const float> &land, float3 from, float3 along, float longest)
{
	const float step = 0.008f;
	float start = 0, end = longest;
	cut(from.x, along.x, start, end);
	cut(from.z, along.z, start, end);
	for (float t = start; t < end; t += step)
	{
		float3 p = from + along * t;
		if (p.y < bottom) return nothing;
		if (p.y > heightAt(land, p.x, p.z)) continue;
		if (t == start) return t;                            // the side of the block
		float above = t - step, below = t;                   // go back to the exact place
		for (int k = 0; k < 8; k++)
		{
			float middle = 0.5f * (above + below);
			p = from + along * middle;
			if (p.y > heightAt(land, p.x, p.z)) above = middle; else below = middle;
		}
		return below;
	}
	return nothing;
}
// is this place on the side of the block, and not on top?
smartAnywhere bool onSide(const smartView<const float> &land, float3 p)
{
	return fmaxf(fabsf(p.x), fabsf(p.z)) > 0.9999f && p.y < heightAt(land, p.x, p.z) - 0.002f;
}
smartCompute findDistance(smartView<const float> land, smartView<float> distance, Eye eye)
{
	smartSize i = smartX(), j = smartY(), w = distance.sizeX(), h = distance.sizeY();
	if (i < w && j < h) distance(i, j) = walk(land, eye.position, eye.ray(i, j, w, h), 8);
}

// ---- stage 4: light. how much does it face the sun, and is something in between?
smartCompute findLight(smartView<const float> land, smartView<const float> distance, smartView<float> light, Eye eye, float3 sun)
{
	smartSize i = smartX(), j = smartY(), w = distance.sizeX(), h = distance.sizeY();
	if (i >= w || j >= h) return;
	light(i, j) = 0;
	if (distance(i, j) == nothing) return;
	float3 p = eye.position + eye.ray(i, j, w, h) * distance(i, j);
	const float d = 0.01f;
	float3 normal = unit(make_float3(heightAt(land, p.x - d, p.z) - heightAt(land, p.x + d, p.z), 2 * d, heightAt(land, p.x, p.z - d) - heightAt(land, p.x, p.z + d)));
	if (onSide(land, p)) normal = fabsf(p.x) > fabsf(p.z) ? make_float3(p.x, 0, 0) : make_float3(0, 0, p.z);
	float facing = dot(normal, sun);
	bool shadow = facing <= 0 || walk(land, p + normal * 0.01f, sun, 1.5f) != nothing;
	light(i, j) = 0.25f + 0.1f * normal.y + (shadow ? 0 : 0.75f * facing); // some light comes from the whole sky
}

// ---- stage 5: color. water, grass, rock and snow, and mist far away
smartAnywhere float3 mix(float3 a, float3 b, float t) { t = t < 0 ? 0 : t > 1 ? 1 : t; return a * (1 - t) + b * t; }
smartCompute color(smartView<const float> land, smartView<const float> distance, smartView<const float> light, smartView<uchar4> picture, Eye eye)
{
	smartSize i = smartX(), j = smartY(), w = distance.sizeX(), h = distance.sizeY();
	if (i >= w || j >= h) return;
	float3 along = eye.ray(i, j, w, h), sky = mix(make_float3(0.75f, 0.85f, 0.95f), make_float3(0.25f, 0.45f, 0.8f), along.y * 2 + 0.7f), c = sky;
	if (distance(i, j) != nothing)
	{
		float3 p = eye.position + along * distance(i, j);
		c = mix(make_float3(0.25f, 0.45f, 0.15f), make_float3(0.45f, 0.4f, 0.35f), p.y * 12);
		c = mix(c, make_float3(1, 1, 1), (p.y - 0.12f) * 25);
		c = mix(make_float3(0.1f, 0.25f, 0.45f), c, (p.y + 0.12f) * 30);
		if (onSide(land, p)) c = make_float3(0.35f, 0.25f, 0.18f);
		c = mix(c * light(i, j), sky, (distance(i, j) - 3) * 0.2f);
	}
	// screens are darker than the numbers say, so the square root makes it look right
	picture(i, j) = make_uchar4((unsigned char)(255 * sqrtf(fminf(c.x, 1))), (unsigned char)(255 * sqrtf(fminf(c.y, 1))), (unsigned char)(255 * sqrtf(fminf(c.z, 1))), 255);
}

int main(int argc, char **argv)
try
{
	const int w = 800, h = 600;
	auto land = smartOwn<float>(256, 256);
	auto distance = smartOwn<float>(w, h), light = smartOwn<float>(w, h);
	auto picture = smartOwn<uchar4>(w, h);
	const float3 sun = unit(make_float3(0.7f, 0.5f, 0.2f));

	auto draw = [&](float time, const Eye &eye) {
		smartLaunch(makeLand, land.shape(), land, time);
		smartLaunch(findDistance, distance.shape(), land, distance, eye);
		smartLaunch(findLight, light.shape(), land, distance, light, eye, sun);
		smartLaunch(color, picture.shape(), land, distance, light, picture, eye);
	};

	if (argc > 1) // every stage as a picture
	{
		std::string folder = argv[1];
		draw(0, lookFrom(0.6f, 0.5f, 3.6f));
		smartSave(land, (folder + "/graphics_1_land.png").c_str());
		smartSave(distance, (folder + "/graphics_2_distance.png").c_str(), 2.4f, 4.8f);
		smartSave(light, (folder + "/graphics_3_light.png").c_str(), 0, 1.1f, smartGray);
		smartSave(picture, (folder + "/graphics_4_picture.png").c_str());
		return 0;
	}

	smartWindow window(w, h, "graphics pipeline");
	float yaw = 0.6f, pitch = 0.5f, far = 3.6f, time = 0;
	smartSize x, y, lastX = 0, lastY = 0;
	bool held = false;
	for (int stage = 4; window.isOpen(); time += 0.01f)
	{
		for (int k = 1; k <= 4; k++) if (window.pressed('0' + k)) stage = k;
		const bool now = window.mouse(x, y);
		if (now && held && stage != 1) { yaw -= (x - lastX) * 0.006f; pitch += (y - lastY) * 0.006f; }
		held = now; lastX = x; lastY = y;
		pitch = pitch < 0.15f ? 0.15f : pitch > 1.5f ? 1.5f : pitch;
		far *= (float)pow(0.93, window.scroll());
		far = far < 1.6f ? 1.6f : far > 6 ? 6 : far;

		smartTimer timer;
		draw(time, lookFrom(yaw, pitch, far));
		char text[64];
		snprintf(text, sizeof(text), "%.1f ms", timer.milliseconds());
		window.label(text);
		if (stage == 1) window.show(land);
		if (stage == 2) window.show(distance, 2.4f, 4.8f);
		if (stage == 3) window.show(light, 0, 1.1f, smartGray);
		if (stage == 4) window.show(picture);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
