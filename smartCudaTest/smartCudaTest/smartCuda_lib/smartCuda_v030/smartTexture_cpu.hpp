/*
 *  SMART CUDA 0.3: textures on the CPU, with the same results as on a GPU, but without its rounding.
 *  Included by smartTexture.hpp
 */

#pragma once

SMART_BEGIN

namespace smartDetail
{
	inline void addPart(float &sum, float v, float part) { sum += v * part; }
	inline void addPart(float &sum, unsigned char v, float part) { sum += v * (part / 255); }
	inline void addPart(float &sum, unsigned short v, float part) { sum += v * (part / 65535); }
	inline void addPart(float2 &sum, const float2 &v, float part) { sum.x += v.x * part; sum.y += v.y * part; }
	inline void addPart(float4 &sum, const float4 &v, float part) { sum.x += v.x * part; sum.y += v.y * part; sum.z += v.z * part; sum.w += v.w * part; }
	inline void addPart(float4 &sum, const uchar4 &v, float part) { addPart(sum.x, v.x, part); addPart(sum.y, v.y, part); addPart(sum.z, v.z, part); addPart(sum.w, v.w, part); }

	template <typename T> struct TexturePlace
	{
		const T *data;
		smartSize nx, ny, nz;
		smartEdge edge;
		bool blended;

		// the element that is there, or -1 if there is none
		smartSize inside(smartSize i, smartSize n) const
		{
			if (i >= 0 && i < n) return i;
			if (edge == smartEdgeSame) return i < 0 ? 0 : n - 1;
			if (edge == smartEdgeZero) return -1;
			const smartSize length = edge == smartEdgeWrap ? n : 2 * n;
			i = (i % length + length) % length;
			return i < n ? i : length - 1 - i;
		}
		// the first element, and how much of the second one
		smartSize split(float x, float &second) const
		{
			const float first = floorf(blended ? x : x + 0.5f);
			second = blended ? x - first : 0;
			return first > -1e18f && first < 1e18f ? (smartSize)first : 0; // also for NaN
		}
		template <typename Value> void add(Value &sum, smartSize u, smartSize v, smartSize w, float part) const
		{
			if (part != 0 && u >= 0 && v >= 0 && w >= 0) addPart(sum, data[u + nx * (v + ny * w)], part);
		}
		// four elements of a plane
		template <typename Value> void addPlane(Value &sum, smartSize i, smartSize j, smartSize w, float px, float py, float part) const
		{
			const smartSize u0 = inside(i, nx), u1 = inside(i + 1, nx), v0 = inside(j, ny), v1 = inside(j + 1, ny);
			add(sum, u0, v0, w, (1 - px) * (1 - py) * part);
			add(sum, u1, v0, w, px * (1 - py) * part);
			add(sum, u0, v1, w, (1 - px) * py * part);
			add(sum, u1, v1, w, px * py * part);
		}
		template <typename Value> Value read2D(float x, float y) const
		{
			float px, py;
			const smartSize i = split(x, px), j = split(y, py);
			Value sum = Value();
			addPlane(sum, i, j, 0, px, py, 1);
			return sum;
		}
		template <typename Value> Value read3D(float x, float y, float z) const
		{
			float px, py, pz;
			const smartSize i = split(x, px), j = split(y, py), k = split(z, pz);
			Value sum = Value();
			addPlane(sum, i, j, inside(k, nz), px, py, 1 - pz);
			if (pz != 0) addPlane(sum, i, j, inside(k + 1, nz), px, py, pz);
			return sum;
		}
	};

	template <typename T> struct TextureStore
	{
		T *data = NULL;
		smartEdge edge = smartEdgeSame;
		bool blended = true;
		void make(smartSize nx, smartSize ny, smartSize nz, smartEdge _edge, bool _blended)
		{
			data = (T *)allocate(nx * ny * nz * sizeof(T), smartDevice);
			edge = _edge; blended = _blended;
		}
		void fill(const T *from, smartSize nx, smartSize ny, smartSize nz) { copyBytes(data, from, nx * ny * nz * sizeof(T)); }
		void free() noexcept { release(data, smartDevice); }
		TexturePlace<T> place(smartSize nx, smartSize ny, smartSize nz) const { return TexturePlace<T>{data, nx, ny, nz, edge, blended}; }
	};
}

SMART_END
