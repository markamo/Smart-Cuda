/*
 *  SMART CUDA 0.3.5: drawing 3D points, 3D volumes and contours
 *
 *      smartCamera camera;                                      // looks at a scene from -1 to 1
 *      auto picture = smartDrawPoints(points, 800, 600, camera);  // points: float3 or float4 with x, y, z
 *      auto picture = smartDrawVolume(density, 800, 600, camera, smartVoxels, 0.5f);
 *      auto picture = smartDrawContours(heights, 800, 600, 10);
 *      smartSave(picture, "picture.png");
 *
 *  Drawn by kernels, so no window or graphics card is needed. smartWindow shows the same live.
 */

#pragma once

#include "smartImage.hpp"

SMART_BEGIN

// how a volume is drawn
enum smartVolumeStyle
{
	smartGlow,    // high values shine, low values are transparent
	smartSurface, // the surface where the value is level
	smartVoxels   // each element above level is a cube
};

// where a 3D scene is seen from. x points to the right, y up and z to the viewer, before turning
struct smartCamera
{
	float x = 0, y = 0, z = 0;       // the point it looks at
	float radius = 1;                // how far the scene goes from that point
	float yaw = 0.6f, pitch = 0.35f; // turned to the side and up, in radians
	float zoom = 1;
};

namespace smartDetail
{
	struct Vector { float x, y, z; };
	smartAnywhere inline Vector operator+(Vector a, Vector b) { return Vector{a.x + b.x, a.y + b.y, a.z + b.z}; }
	smartAnywhere inline Vector operator-(Vector a, Vector b) { return Vector{a.x - b.x, a.y - b.y, a.z - b.z}; }
	smartAnywhere inline Vector operator*(Vector a, float s) { return Vector{a.x * s, a.y * s, a.z * s}; }
	smartAnywhere inline float dot(Vector a, Vector b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
	smartAnywhere inline Vector unit(Vector a) { float l = sqrtf(dot(a, a)); return l > 0 ? a * (1 / l) : a; }

	// the camera, ready for a picture of w x h pixels
	struct Eye
	{
		Vector position, right, up, forward;
		float focal, middleX, middleY;

		// the pixel of a point, and its distance. false if it is behind the camera
		smartAnywhere bool project(Vector p, float &px, float &py, float &depth) const
		{
			Vector d = p - position;
			depth = dot(d, forward);
			if (depth < 1e-6f) return false;
			px = middleX + dot(d, right) * focal / depth;
			py = middleY - dot(d, up) * focal / depth;
			return true;
		}
		smartAnywhere Vector ray(float px, float py) const
		{
			return unit(forward + right * ((px - middleX) / focal) + up * ((middleY - py) / focal));
		}
	};
	inline Eye eyeOf(const smartCamera &c, smartSize w, smartSize h)
	{
		const float cy = cosf(c.yaw), sy = sinf(c.yaw), cp = cosf(c.pitch), sp = sinf(c.pitch);
		const Vector back = {sy * cp, sp, cy * cp};
		Eye eye;
		eye.position = Vector{c.x, c.y, c.z} + back * (4 * c.radius / (c.zoom > 0.01f ? c.zoom : 0.01f));
		eye.forward = back * -1;
		eye.right = Vector{cy, 0, -sy};
		eye.up = Vector{-sy * sp, cp, -cy * sp};
		eye.focal = 1.05f * (w < h ? w : h);
		eye.middleX = w * 0.5f;
		eye.middleY = h * 0.5f;
		return eye;
	}

	smartAnywhere inline uchar4 shade(uchar4 c, float light)
	{
		return make_uchar4((unsigned char)(c.x * light), (unsigned char)(c.y * light), (unsigned char)(c.z * light), 255);
	}
	smartAnywhere inline uchar4 background() { return make_uchar4(12, 12, 20, 255); }

	////////////////////////////////////////////////////////////////////////////
	// points: each adds light to the pixels around it. whole numbers, so that the order does not matter

	struct PointStyle { float radius, brightness; Range range; bool colored; };

	template <typename P>
	smartCompute addPoint(smartView<P> points, smartView<float> values, smartView<unsigned int, smartWrite> light, int w, int h, Eye eye, PointStyle style)
	{
		smartSize n = smartX();
		if (n >= points.size()) return;
		float px, py, depth;
		if (!eye.project(Vector{points[n].x, points[n].y, points[n].z}, px, py, depth)) return;
		float r = style.radius * eye.focal / depth;
		float strength = style.brightness * 255;
		if (r < 1.2f) { strength *= r * r / 1.44f; r = 1.2f; } // small and far away: darker, not smaller
		if (r > 40) r = 40;
		if (!(px > -r && py > -r && px < w + r && py < h + r)) return;
		uchar4 color = make_uchar4(150, 190, 255, 255);
		if (style.colored) { float t = scaled(values[n], style.range); if (t < 0) return; color = heatColor(0.25f + 0.75f * t); }
		for (int y = (int)floorf(py - r); y <= (int)(py + r); y++)
			for (int x = (int)floorf(px - r); x <= (int)(px + r); x++)
			{
				if (x < 0 || y < 0 || x >= w || y >= h) continue;
				float dx = x + 0.5f - px, dy = y + 0.5f - py, far = 1 - (dx * dx + dy * dy) / (r * r);
				if (far <= 0) continue;
				float amount = strength * far * far / 255;
				smartSize at = (x + (smartSize)w * y) * 3;
				atomicAdd(&light[at], (unsigned int)(color.x * amount * 16 + 0.5f));
				atomicAdd(&light[at + 1], (unsigned int)(color.y * amount * 16 + 0.5f));
				atomicAdd(&light[at + 2], (unsigned int)(color.z * amount * 16 + 0.5f));
			}
	}
	smartAnywhere inline unsigned char brightnessOf(unsigned int light, unsigned char under)
	{
		return (unsigned char)(under + (255 - under) * (1 - expf(-(float)light / (16 * 160))) + 0.5f);
	}
	template <typename Pixel> // a template, so that several files can include it
	smartCompute lightToPixels(smartView<unsigned int, smartWrite> light, smartView<Pixel, smartWrite> pixels)
	{
		smartSize i = smartX();
		if (i >= pixels.size()) return;
		uchar4 b = background();
		pixels[i] = make_uchar4(brightnessOf(light[i * 3], b.x), brightnessOf(light[i * 3 + 1], b.y), brightnessOf(light[i * 3 + 2], b.z), 255);
		light[i * 3] = light[i * 3 + 1] = light[i * 3 + 2] = 0; // ready for the next picture
	}

	////////////////////////////////////////////////////////////////////////////
	// solid balls: for each pixel, the smallest number wins. the distance is in its high half, the color in the low half

	const unsigned long long nothing = ~0ull;

	template <typename P>
	smartCompute addBall(smartView<P> points, smartView<float> values, smartView<unsigned long long, smartWrite> nearest, int w, int h, Eye eye, PointStyle style)
	{
		smartSize n = smartX();
		if (n >= points.size()) return;
		float px, py, depth;
		if (!eye.project(Vector{points[n].x, points[n].y, points[n].z}, px, py, depth) || depth <= style.radius) return;
		float r = style.radius * eye.focal / depth;
		if (r < 0.75f) r = 0.75f; // far away: still one pixel
		if (!(px > -r && py > -r && px < w + r && py < h + r)) return;
		uchar4 color = style.colored ? colorOf(scaled(values[n], style.range), smartHeat) : make_uchar4(130, 190, 255, 255);
		int x0 = (int)floorf(px - r), x1 = (int)(px + r), y0 = (int)floorf(py - r), y1 = (int)(py + r);
		if (x0 < 0) x0 = 0;
		if (y0 < 0) y0 = 0;
		if (x1 >= w) x1 = w - 1;
		if (y1 >= h) y1 = h - 1;
		for (int y = y0; y <= y1; y++)
			for (int x = x0; x <= x1; x++)
			{
				float dx = (x + 0.5f - px) / r, dy = (y + 0.5f - py) / r, rest = 1 - dx * dx - dy * dy;
				if (rest <= 0) continue;
				float front = sqrtf(rest), distance = depth - style.radius * front;
				float above = eye.up.y * -dy + eye.right.y * dx - eye.forward.y * front;
				uchar4 c = shade(color, 0.2f + 0.45f * front + 0.35f * (0.5f + 0.5f * above));
				unsigned int bits;
				memcpy(&bits, &distance, sizeof(bits)); // larger positive floats have larger bits
				atomicMin(&nearest[x + (smartSize)w * y], (unsigned long long)bits << 32 | (unsigned int)c.x << 16 | (unsigned int)c.y << 8 | c.z);
			}
	}
	template <typename Pixel>
	smartCompute ballsToPixels(smartView<unsigned long long, smartWrite> nearest, smartView<Pixel, smartWrite> pixels)
	{
		smartSize i = smartX();
		if (i >= pixels.size()) return;
		unsigned long long v = nearest[i];
		pixels[i] = v == nothing ? background() : make_uchar4((unsigned char)(v >> 16 & 255), (unsigned char)(v >> 8 & 255), (unsigned char)(v & 255), 255);
	}
	template <typename Number>
	smartCompute emptyPixels(smartView<Number, smartWrite> nearest) { if (smartX() < nearest.size()) nearest[smartX()] = nothing; }

	////////////////////////////////////////////////////////////////////////////
	// volumes: follows a ray through the elements for each pixel. positions are in elements

	struct VolumeStyle { smartVolumeStyle style; float level; Range range; };

	template <typename T> smartAnywhere float clampedAt(const smartView<T> &d, smartSize x, smartSize y, smartSize z)
	{
		x = x < 0 ? 0 : x >= d.sizeX() ? d.sizeX() - 1 : x;
		y = y < 0 ? 0 : y >= d.sizeY() ? d.sizeY() - 1 : y;
		z = z < 0 ? 0 : z >= d.sizeZ() ? d.sizeZ() - 1 : z;
		return (float)d(x, y, z);
	}
	// between the elements. the center of element 0 is at 0.5
	template <typename T> smartAnywhere float smoothAt(const smartView<T> &d, Vector p)
	{
		float fx = floorf(p.x - 0.5f), fy = floorf(p.y - 0.5f), fz = floorf(p.z - 0.5f), sum = 0;
		float u = p.x - 0.5f - fx, v = p.y - 0.5f - fy, w = p.z - 0.5f - fz;
		for (int k = 0; k < 2; k++)
			for (int j = 0; j < 2; j++)
				for (int i = 0; i < 2; i++)
				{
					float part = (i ? u : 1 - u) * (j ? v : 1 - v) * (k ? w : 1 - w);
					if (part > 0) sum += part * clampedAt(d, (smartSize)fx + i, (smartSize)fy + j, (smartSize)fz + k);
				}
		return sum;
	}
	// where the ray is inside the box from 0 to size. side is the direction in which it enters
	smartAnywhere inline bool crossBox(const float *from, const float *along, const float *size, float &in, float &out, int &side)
	{
		in = 0; out = 1e30f; side = 2;
		for (int a = 0; a < 3; a++)
		{
			if (fabsf(along[a]) < 1e-9f) { if (from[a] < 0 || from[a] > size[a]) return false; continue; }
			float t0 = -from[a] / along[a], t1 = (size[a] - from[a]) / along[a];
			if (t0 > t1) { float t = t0; t0 = t1; t1 = t; }
			if (t0 > in) { in = t0; side = a; }
			if (t1 < out) out = t1;
		}
		return in < out;
	}

	template <typename T>
	smartAnywhere uchar4 lookThrough(const smartView<T> &data, Vector from, Vector along, VolumeStyle how)
	{
		const float size[3] = {(float)data.sizeX(), (float)data.sizeY(), (float)data.sizeZ()};
		const float f[3] = {from.x, from.y, from.z}, d[3] = {along.x, along.y, along.z};
		const float longest = size[0] > size[1] ? (size[0] > size[2] ? size[0] : size[2]) : (size[1] > size[2] ? size[1] : size[2]);
		float in, out;
		int side;
		if (!crossBox(f, d, size, in, out, side)) return background();

		if (how.style == smartVoxels) // from element to element
		{
			smartSize at[3];
			float next[3];
			for (int a = 0; a < 3; a++)
			{
				float p = f[a] + d[a] * (in + 1e-4f);
				at[a] = (smartSize)floorf(p);
				if (at[a] < 0) at[a] = 0;
				if (at[a] >= (smartSize)size[a]) at[a] = (smartSize)size[a] - 1;
				next[a] = fabsf(d[a]) < 1e-9f ? 1e30f : ((d[a] > 0 ? at[a] + 1 : at[a]) - f[a]) / d[a];
			}
			float t = in;
			while (true)
			{
				float v = (float)data(at[0], at[1], at[2]);
				if (v >= how.level)
				{
					float light = side == 1 ? 1.0f : side == 0 ? 0.62f : 0.8f;
					for (int a = 0; a < 3; a++) // darker lines around each cube
					{
						if (a == side) continue;
						float p = f[a] + d[a] * t - at[a];
						if (p < 0.05f || p > 0.95f) { light *= 0.7f; break; }
					}
					return shade(colorOf(0.2f + 0.8f * scaled(v, how.range), smartHeat), light);
				}
				side = next[0] < next[1] ? (next[0] < next[2] ? 0 : 2) : (next[1] < next[2] ? 1 : 2);
				t = next[side];
				at[side] += d[side] > 0 ? 1 : -1;
				if (at[side] < 0 || at[side] >= (smartSize)size[side]) return background();
				next[side] += fabsf(1 / d[side]);
			}
		}
		if (how.style == smartSurface)
		{
			const float step = 0.5f;
			float before = in;
			for (float t = in; t < out; before = t, t += step)
			{
				if (!(smoothAt(data, from + along * t) >= how.level)) continue;
				Vector normal = {0, 0, 0};
				if (t == in) (side == 0 ? normal.x : side == 1 ? normal.y : normal.z) = d[side] > 0 ? -1.0f : 1.0f; // cut open by the box
				else
				{
					float low = before, high = t;
					for (int i = 0; i < 6; i++) { float m = (low + high) / 2; if (smoothAt(data, from + along * m) >= how.level) high = m; else low = m; }
					Vector p = from + along * high;
					normal = unit(Vector{smoothAt(data, p - Vector{1, 0, 0}) - smoothAt(data, p + Vector{1, 0, 0}),
						smoothAt(data, p - Vector{0, 1, 0}) - smoothAt(data, p + Vector{0, 1, 0}), smoothAt(data, p - Vector{0, 0, 1}) - smoothAt(data, p + Vector{0, 0, 1})});
				}
				float facing = -dot(normal, along), above = 0.5f + 0.5f * normal.y;
				return shade(make_uchar4(130, 190, 255, 255), 0.15f + 0.6f * (facing > 0 ? facing : 0) + 0.25f * above);
			}
			return background();
		}
		// smartGlow, from front to back
		const float step = longest > 128 ? longest / 256 : 0.5f;
		float red = 0, green = 0, blue = 0, clear = 1;
		for (float t = in + step / 2; t < out && clear > 0.01f; t += step)
		{
			float v = scaled(smoothAt(data, from + along * t), how.range);
			if (!(v > 0)) continue;
			float covered = 1 - expf(-v * v * step * 12 / longest);
			uchar4 c = heatColor(v);
			red += c.x * covered * clear; green += c.y * covered * clear; blue += c.z * covered * clear;
			clear *= 1 - covered;
		}
		uchar4 b = background();
		return make_uchar4((unsigned char)(red + b.x * clear), (unsigned char)(green + b.y * clear), (unsigned char)(blue + b.z * clear), 255);
	}
	template <typename T>
	smartCompute volumeKernel(smartView<T> data, smartView<uchar4, smartWrite> pixels, int w, int h, Eye eye, VolumeStyle how)
	{
		smartSize i = smartX(), j = smartY();
		if (i >= w || j >= h) return;
		smartSize longest = data.sizeX() > data.sizeY() ? data.sizeX() : data.sizeY();
		if (data.sizeZ() > longest) longest = data.sizeZ();
		Vector middle = {data.sizeX() * 0.5f, data.sizeY() * 0.5f, data.sizeZ() * 0.5f};
		pixels[i + w * j] = lookThrough(data, eye.position * (longest * 0.5f) + middle, eye.ray(i + 0.5f, j + 0.5f), how);
	}

	////////////////////////////////////////////////////////////////////////////
	// contours

	template <typename T> smartAnywhere float smooth2D(const smartView<T> &d, float x, float y)
	{
		return smoothAt(d, Vector{x, y, 0.5f});
	}
	template <typename T>
	smartCompute contourKernel(smartView<T> data, smartView<uchar4, smartWrite> pixels, int w, int h, Range range, int levels, smartColors colors)
	{
		smartSize i = smartX(), j = smartY();
		if (i >= w || j >= h) return;
		int band[3];
		for (int k = 0; k < 3; k++) // this pixel, the one to the right and the one below
		{
			float t = scaled(smooth2D(data, (i + (k == 1) + 0.5f) * data.sizeX() / w, (j + (k == 2) + 0.5f) * data.sizeY() / h), range);
			band[k] = t < 0 ? -1 : t >= 1 ? levels - 1 : (int)(t * levels);
		}
		uchar4 color = colorOf(band[0] < 0 ? -1.0f : (band[0] + 0.5f) / levels, colors);
		bool line = band[0] >= 0 && band[1] >= 0 && band[2] >= 0 && (band[0] != band[1] || band[0] != band[2]);
		bool dark = color.x * 2 + color.y * 5 + color.z < 8 * 90;
		pixels[i + w * j] = line ? (dark ? make_uchar4(200, 200, 200, 255) : make_uchar4(20, 20, 20, 255)) : color;
	}

	////////////////////////////////////////////////////////////////////////////
	// drawing into existing pixels, on the GPU that has the data

	inline void checkSize(smartSize w, smartSize h)
	{
		if (w < 1 || h < 1 || w > 32768 || h > 32768) smartFail("cannot draw a picture of %lld x %lld pixels", w, h);
	}
	template <typename P, int location> void checkPoints(const smartMemory<P, location> &points, const smartMemory<float, location> &values)
	{
		if (values.size() != 0 && values.size() != points.size()) smartFail("%lld points need as many values, not %lld", points.size(), values.size());
	}

	// light has 3 numbers for each pixel, all 0
	template <typename P>
	void drawPoints(const smartMemory<P> &points, const smartMemory<float> &values, const smartMemory<unsigned int> &light, const smartMemory<uchar4> &pixels,
		smartSize w, smartSize h, const Eye &eye, const PointStyle &style)
	{
		smartLaunch(addPoint<typename std::remove_const<P>::type>, points.size(), points, values, light, (int)w, (int)h, eye, style);
		smartLaunch(lightToPixels<uchar4>, pixels.size(), light, pixels);
	}
	template <typename P>
	void drawBalls(const smartMemory<P> &points, const smartMemory<float> &values, const smartMemory<unsigned long long> &nearest, const smartMemory<uchar4> &pixels,
		smartSize w, smartSize h, const Eye &eye, const PointStyle &style)
	{
		smartLaunch(emptyPixels<unsigned long long>, nearest.size(), nearest);
		smartLaunch(addBall<typename std::remove_const<P>::type>, points.size(), points, values, nearest, (int)w, (int)h, eye, style);
		smartLaunch(ballsToPixels<uchar4>, pixels.size(), nearest, pixels);
	}
	template <typename T>
	void drawVolume(const smartMemory<T> &data, const smartMemory<uchar4> &pixels, smartSize w, smartSize h, smartCamera camera, const VolumeStyle &how)
	{
		camera.x = camera.y = camera.z = 0;
		camera.radius = 1;
		smartLaunch(volumeKernel<typename std::remove_const<T>::type>, {w, h}, data, pixels, (int)w, (int)h, eyeOf(camera, w, h), how);
	}
	template <typename T>
	VolumeStyle volumeStyle(const smartMemory<T> &data, smartVolumeStyle style, float level, float low, float high)
	{
		static_assert(std::is_arithmetic<typename std::remove_const<T>::type>::value, "Smart CUDA: only numbers can be shown");
		if (data.size() == 0) smartFail("there is no data to show");
		if (data.sizeW() > 1) smartFail("only 3D data can be shown as a volume. use slice() to show one of the volumes");
		Range range = rangeOf(data, low, high);
		return VolumeStyle{style, level == level ? level : (range.low + range.high) / 2, range};
	}
	inline void checkLevels(int levels) { if (levels < 1 || levels > 1000) smartFail("contours need 1 to 1000 levels, not %d", levels); }

	// CPU memory is copied to the GPU first
	template <typename T, int location, typename F> auto withDevice(const smartMemory<T, location> &data, const F &work)
	{
		[[maybe_unused]] const int gpu = data.data() == NULL ? smartCurrentDevice() : data.device(); // empty memory is nowhere
		if constexpr (location == smartDevice) { smartOnDevice on(gpu); return work(data); }
		else if constexpr (location == smartUnified) { smartOnDevice on(gpu); return work(asDevice(data)); }
		else
		{
			smartMemory<typename std::remove_const<T>::type> copy;
			copy = data;
			return work(copy);
		}
	}
}

// points as small lights. points: float3 or float4 with x, y and z. values, one for each point, choose the colors.
// radius is their size in the scene. more brightness for few points, less for many
template <typename P, int location>
[[nodiscard]] smartMemory<uchar4> smartDrawPoints(const smartMemory<P, location> &points, const smartMemory<float, location> &values, smartSize w, smartSize h,
	const smartCamera &camera = smartCamera(), float radius = 0.01f, float brightness = 1, float low = NAN, float high = NAN)
{
	smartDetail::checkSize(w, h);
	smartDetail::checkPoints(points, values);
	return smartDetail::withDevice(points, [&](const auto &p) {
		return smartDetail::withDevice(values, [&](const auto &v) {
			auto pixels = smartOwn<uchar4>(w, h);
			auto light = smartOwn<unsigned int>(w * h * 3);
			const bool colored = v.size() > 0;
			smartDetail::PointStyle style = {radius, brightness, colored ? smartDetail::rangeOf(v, low, high) : smartDetail::Range{0, 1}, colored};
			smartDetail::drawPoints(p, v, light, pixels, w, h, smartDetail::eyeOf(camera, w, h), style);
			smartWait(); // light is about to be freed
			return pixels;
		});
	});
}
template <typename P, int location>
[[nodiscard]] smartMemory<uchar4> smartDrawPoints(const smartMemory<P, location> &points, smartSize w, smartSize h,
	const smartCamera &camera = smartCamera(), float radius = 0.01f, float brightness = 1)
{
	return smartDrawPoints(points, smartMemory<float, location>(), w, h, camera, radius, brightness);
}

// points as solid balls, which hide what is behind them. values, one for each point, choose the colors
template <typename P, int location>
[[nodiscard]] smartMemory<uchar4> smartDrawBalls(const smartMemory<P, location> &points, const smartMemory<float, location> &values, smartSize w, smartSize h,
	const smartCamera &camera = smartCamera(), float radius = 0.02f, float low = NAN, float high = NAN)
{
	smartDetail::checkSize(w, h);
	smartDetail::checkPoints(points, values);
	return smartDetail::withDevice(points, [&](const auto &p) {
		return smartDetail::withDevice(values, [&](const auto &v) {
			auto pixels = smartOwn<uchar4>(w, h);
			auto nearest = smartOwn<unsigned long long>(w * h);
			const bool colored = v.size() > 0;
			smartDetail::PointStyle style = {radius, 1, colored ? smartDetail::rangeOf(v, low, high) : smartDetail::Range{0, 1}, colored};
			smartDetail::drawBalls(p, v, nearest, pixels, w, h, smartDetail::eyeOf(camera, w, h), style);
			smartWait();
			return pixels;
		});
	});
}
template <typename P, int location>
[[nodiscard]] smartMemory<uchar4> smartDrawBalls(const smartMemory<P, location> &points, smartSize w, smartSize h, const smartCamera &camera = smartCamera(), float radius = 0.02f)
{
	return smartDrawBalls(points, smartMemory<float, location>(), w, h, camera, radius);
}

// 3D data. the longest side goes from -1 to 1. without a level, it is halfway between low and high
template <typename T, int location>
[[nodiscard]] smartMemory<uchar4> smartDrawVolume(const smartMemory<T, location> &data, smartSize w, smartSize h, const smartCamera &camera = smartCamera(),
	smartVolumeStyle style = smartGlow, float level = NAN, float low = NAN, float high = NAN)
{
	smartDetail::checkSize(w, h);
	return smartDetail::withDevice(data, [&](const auto &d) {
		auto how = smartDetail::volumeStyle(d, style, level, low, high);
		auto pixels = smartOwn<uchar4>(w, h);
		smartDetail::drawVolume(d, pixels, w, h, camera, how);
		smartWait(); // d may be about to be freed
		return pixels;
	});
}

// 2D data as a map, with a line between the levels
template <typename T, int location>
[[nodiscard]] smartMemory<uchar4> smartDrawContours(const smartMemory<T, location> &data, smartSize w, smartSize h, int levels = 10,
	float low = NAN, float high = NAN, smartColors colors = smartHeat)
{
	smartDetail::checkSize(w, h);
	smartDetail::checkPicture(data);
	smartDetail::checkLevels(levels);
	return smartDetail::withDevice(data, [&](const auto &d) {
		auto pixels = smartOwn<uchar4>(w, h);
		smartLaunch(smartDetail::contourKernel<typename std::remove_const<T>::type>, {w, h}, d, pixels, (int)w, (int)h, smartDetail::rangeOf(d, low, high), levels, colors);
		smartWait();
		return pixels;
	});
}

// saves a finished picture
template <int location>
void smartSave(const smartMemory<uchar4, location> &picture, const char *path)
{
	if (smartDetail::isNumberFile(path)) { smartDetail::saveNumbers(picture, path); return; }
	if (picture.size() == 0 || picture.sizeZ() > 1 || picture.sizeW() > 1) smartFail("this is not a picture");
	std::vector<uchar4> pixels = picture.toVector();
	smartDetail::savePixels(path, pixels.data(), picture.sizeX(), picture.sizeY());
}

SMART_END
