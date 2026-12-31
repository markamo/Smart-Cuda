/*
 *  SMART CUDA 0.3: ready-made charts, maps and 3D views, side by side on a page
 *
 *      smartPage page(2, 1);                              // 2 panels next to each other
 *      page[0].scatter(rain, flow, "stations").axes("rain (mm)", "flow (m3/s)");
 *      page[1].volume(density);
 *      while (window.isOpen()) { ...compute...; window.show(page); }
 *      smartSave(page, "page.png", 1400, 700);            // or without a window
 *
 *  A page looks at your arrays, and draws what is in them now. They must live as long as the page.
 *  A std::vector is copied when you give it to the page.
 *
 *      page.view("details", 2, 1)[0].line(flow);         // more panels behind the first ones
 *      page[0].opens("details");                         // a click on the title leads there
 *
 *  In a window, for the panel under the mouse:
 *      drag, scroll     move and zoom. in 3D: turn and zoom. on a slice: choose a point
 *      right button     move, in slices and 3D
 *      W A S D Q E      fly, in 3D. shift and drag looks around
 *      X Y Z            look along an axis. on a slice, page up and page down go through the slices
 *      1 to 9           layers on and off, or a click on their names
 *      V C              another style for a volume, and cut a corner out of it
 *      M R H            only this panel, back to the start, help
 *      tab, backspace   the next view, back to the main one. or click on their names
 *
 *  Your own keys: page.key(smartFlyForward, 'I'); the others keep theirs. 0 is no key, page.noKeys() none at all.
 */

#pragma once

#include "smartDraw.hpp"
#include "smartPipeline.hpp"
#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <tuple>

SMART_BEGIN

// the direction that a slice of a volume is seen from
enum smartAxis { smartAlongX, smartAlongY, smartAlongZ };

// what keys do on a page
enum smartAction
{
	smartFlyForward, smartFlyBack, smartFlyLeft, smartFlyRight, smartFlyUp, smartFlyDown, smartLookAround, // while they are down. the last one while dragging
	smartNextSlice, smartLastSlice,                                                                        // also while they are down
	smartLookX, smartLookY, smartLookZ, smartNextStyle, smartCut, smartOnePanel, smartReset, smartHelp, // once for each press
	smartNextView, smartMainView,
	smartLayer1, smartLayer2, smartLayer3, smartLayer4, smartLayer5, smartLayer6, smartLayer7, smartLayer8, smartLayer9,
	smartActions // how many there are
};

namespace smartDetail
{
	// 5 x 7 letters, from space to ~. one byte for each column, lowest bit at the top
	inline const unsigned char *letter(char c)
	{
		static const unsigned char letters[95][5] = {
			{0,0,0,0,0}, {0,0,95,0,0}, {0,7,0,7,0}, {20,127,20,127,20}, {36,42,127,42,18}, {35,19,8,100,98}, {54,73,86,32,80}, {0,8,7,3,0},
			{0,28,34,65,0}, {0,65,34,28,0}, {42,28,127,28,42}, {8,8,62,8,8}, {0,128,112,48,0}, {8,8,8,8,8}, {0,0,96,96,0}, {32,16,8,4,2},
			{62,81,73,69,62}, {0,66,127,64,0}, {114,73,73,73,70}, {33,65,73,77,51}, {24,20,18,127,16}, {39,69,69,69,57}, {60,74,73,73,49}, {65,33,17,9,7},
			{54,73,73,73,54}, {70,73,73,41,30}, {0,0,20,0,0}, {0,64,52,0,0}, {0,8,20,34,65}, {20,20,20,20,20}, {0,65,34,20,8}, {2,1,89,9,6},
			{62,65,93,89,78}, {124,18,17,18,124}, {127,73,73,73,54}, {62,65,65,65,34}, {127,65,65,65,62}, {127,73,73,73,65}, {127,9,9,9,1}, {62,65,65,81,115},
			{127,8,8,8,127}, {0,65,127,65,0}, {32,64,65,63,1}, {127,8,20,34,65}, {127,64,64,64,64}, {127,2,28,2,127}, {127,4,8,16,127}, {62,65,65,65,62},
			{127,9,9,9,6}, {62,65,81,33,94}, {127,9,25,41,70}, {38,73,73,73,50}, {3,1,127,1,3}, {63,64,64,64,63}, {31,32,64,32,31}, {63,64,56,64,63},
			{99,20,8,20,99}, {3,4,120,4,3}, {97,89,73,77,67}, {0,127,65,65,65}, {2,4,8,16,32}, {0,65,65,65,127}, {4,2,1,2,4}, {64,64,64,64,64},
			{0,3,7,8,0}, {32,84,84,120,64}, {127,40,68,68,56}, {56,68,68,68,40}, {56,68,68,40,127}, {56,84,84,84,24}, {0,8,126,9,2}, {24,164,164,156,120},
			{127,8,4,4,120}, {0,68,125,64,0}, {32,64,64,61,0}, {127,16,40,68,0}, {0,65,127,64,0}, {124,4,120,4,120}, {124,8,4,4,120}, {56,68,68,68,56},
			{252,24,36,36,24}, {24,36,36,24,252}, {124,8,4,4,8}, {72,84,84,84,36}, {4,4,63,68,36}, {60,64,64,32,124}, {28,32,64,32,28}, {60,64,48,64,60},
			{68,40,16,40,68}, {76,144,144,144,124}, {68,100,84,76,68}, {0,8,54,65,0}, {0,0,119,0,0}, {0,65,54,8,0}, {2,1,2,4,2}};
		return letters[c < 32 || c > 126 ? '?' - 32 : c - 32];
	}

	////////////////////////////////////////////////////////////////////////////
	// what kernels need to know

	struct Rect
	{
		int x, y, w, h;
		smartAnywhere bool has(double px, double py) const { return px >= x && py >= y && px < x + w && py < y + h; }
	};
	// a direction of a chart. low and high are logarithms if logs is on
	struct Direction
	{
		double low, high;
		bool logs;
		smartAnywhere double at(double v) const { return ((logs ? (v > 0 ? log10(v) : NAN) : v) - low) / (high - low); }
		smartAnywhere double back(double t) const { const double v = low + t * (high - low); return logs ? pow(10.0, v) : v; }
	};
	struct Plane
	{
		Rect r;
		Direction x, y;
		bool down; // y grows downwards, as in pictures
		smartAnywhere double px(double v) const { return r.x + x.at(v) * r.w; }
		smartAnywhere double py(double v) const { const double t = y.at(v); return r.y + (down ? t : 1 - t) * r.h; }
	};

	inline uchar4 seriesColor(int slot) // in this order, neighbours are different for colorblind people too
	{
		static const unsigned char c[8][3] = {{0x33, 0x8c, 0xed}, {0xe7, 0x66, 0x24}, {0x00, 0xa8, 0x88}, {0xd2, 0x8e, 0x05}, {0xe2, 0x4d, 0x8b}, {0x0a, 0xac, 0x23}, {0x98, 0x87, 0xef}, {0xeb, 0x62, 0x63}};
		slot = slot < 0 ? 0 : slot > 7 ? 7 : slot;
		return make_uchar4(c[slot][0], c[slot][1], c[slot][2], 255);
	}
	smartAnywhere inline uchar4 mixColors(uchar4 a, uchar4 b, float t)
	{
		return make_uchar4((unsigned char)(a.x + (b.x - a.x) * t + 0.5f), (unsigned char)(a.y + (b.y - a.y) * t + 0.5f), (unsigned char)(a.z + (b.z - a.z) * t + 0.5f), 255);
	}

	////////////////////////////////////////////////////////////////////////////
	// ink: one number for each pixel of the page. the largest wins, so the order of the threads does not matter.
	// the high half says who wins, the low half is the color, with how much it covers in the last byte

	typedef unsigned long long Ink;
	smartAnywhere inline Ink inkOf(unsigned int order, uchar4 c, float covers)
	{
		return (Ink)order << 32 | (Ink)c.x << 24 | (Ink)c.y << 16 | (Ink)c.z << 8 | (Ink)(unsigned int)(covers * 255 + 0.5f);
	}

	template <typename Pixel> // templates, so that several files can include them
	smartCompute fillPart(smartView<Pixel, smartWrite> picture, Rect r, uchar4 color)
	{
		if (smartX() < r.w && smartY() < r.h) picture(r.x + smartX(), r.y + smartY()) = color;
	}
	template <typename Pixel>
	smartCompute pastePart(smartView<Pixel> from, smartView<Pixel, smartWrite> picture, Rect r)
	{
		if (smartX() < r.w && smartY() < r.h) picture(r.x + smartX(), r.y + smartY()) = from[smartX() + r.w * smartY()];
	}
	template <typename Pixel>
	smartCompute useInk(smartView<Ink, smartWrite> ink, smartView<Pixel, smartWrite> picture, Rect r, float strength)
	{
		if (smartX() >= r.w || smartY() >= r.h) return;
		const smartSize i = r.x + smartX(), j = r.y + smartY();
		const Ink v = ink(i, j);
		if (v == 0) return;
		picture(i, j) = mixColors(picture(i, j), make_uchar4((unsigned char)(v >> 24), (unsigned char)(v >> 16), (unsigned char)(v >> 8), 255), (v & 255) / 255.0f * strength);
		ink(i, j) = 0;
	}
	// how many points are on each pixel. more points are brighter, up to white
	template <typename Pixel>
	smartCompute useCounts(smartView<Ink, smartWrite> ink, smartView<Pixel, smartWrite> picture, Rect r, uchar4 color, float most, float strength)
	{
		if (smartX() >= r.w || smartY() >= r.h) return;
		const smartSize i = r.x + smartX(), j = r.y + smartY();
		const Ink v = ink(i, j);
		if (v == 0) return;
		const float t = most > 1 ? logf((float)v) / logf(most) : 1;
		const uchar4 dot = t < 0.6f ? mixColors(picture(i, j), color, 0.35f + 0.65f * t / 0.6f) : mixColors(color, make_uchar4(255, 255, 255, 255), (t - 0.6f) * 2);
		picture(i, j) = mixColors(picture(i, j), dot, strength);
		ink(i, j) = 0;
	}

	// a line between two pixels, with round ends
	__device__ inline void inkLine(const smartView<Ink, smartWrite> &ink, Rect r, double x0, double y0, double x1, double y1, float thick, uchar4 color, float strength = 1)
	{
		// only the part inside of the panel
		const double dx = x1 - x0, dy = y1 - y0, p[4] = {-dx, dx, -dy, dy}, q[4] = {x0 - (r.x - 4), r.x + r.w + 4 - x0, y0 - (r.y - 4), r.y + r.h + 4 - y0};
		double from = 0, to = 1;
		if (!(dx - dx == 0) || !(dy - dy == 0)) return; // NaN: a gap in the line
		for (int k = 0; k < 4; k++)
		{
			if (p[k] == 0) { if (q[k] < 0) return; continue; }
			const double t = q[k] / p[k];
			if (p[k] < 0) { if (t > from) from = t; } else if (t < to) to = t;
		}
		if (from > to) return;
		const float ax = (float)(x0 + dx * from), ay = (float)(y0 + dy * from), bx = (float)(x0 + dx * to), by = (float)(y0 + dy * to);
		const float ux = bx - ax, uy = by - ay, length = ux * ux + uy * uy;
		const bool flat = fabsf(ux) >= fabsf(uy);
		const float a = flat ? ax : ay, b = flat ? bx : by, side = thick * 0.75f + 1;
		const int first = (int)floorf((a < b ? a : b) - thick), last = (int)floorf((a < b ? b : a) + thick);
		for (int m = first; m <= last; m++)
		{
			float t = fabsf(b - a) > 1e-6f ? (m + 0.5f - a) / (b - a) : 0;
			t = t < 0 ? 0 : t > 1 ? 1 : t;
			const float middle = flat ? ay + uy * t : ax + ux * t;
			for (int n = (int)floorf(middle - side); n <= (int)floorf(middle + side); n++)
			{
				const int i = flat ? m : n, j = flat ? n : m;
				if (!r.has(i, j)) continue;
				const float ex = i + 0.5f - ax, ey = j + 0.5f - ay;
				float s = length > 0 ? (ex * ux + ey * uy) / length : 0;
				s = s < 0 ? 0 : s > 1 ? 1 : s;
				const float far = sqrtf((ex - ux * s) * (ex - ux * s) + (ey - uy * s) * (ey - uy * s));
				float covers = thick / 2 + 0.5f - far;
				covers = covers > 1 ? 1 : covers;
				if (covers > 0) atomicMax(&ink(i, j), inkOf((unsigned int)(covers * strength * 255) + 1, color, covers * strength));
			}
		}
	}

	struct PointLook { Plane plane; float radius; uchar4 color; Range range; bool colored; };
	template <typename Number>
	smartCompute inkPoints(smartView<Number> x, smartView<Number> y, smartView<Number> values, smartView<Ink, smartWrite> ink, PointLook look)
	{
		const smartSize n = smartX();
		if (n >= x.size()) return;
		const float px = (float)look.plane.px(x[n]), py = (float)look.plane.py(y[n]), ring = look.radius >= 4 ? 1.5f : 0, r = look.radius + ring;
		const Rect &a = look.plane.r;
		if (!(px > a.x - r && py > a.y - r && px < a.x + a.w + r && py < a.y + a.h + r)) return; // also NaN
		uchar4 color = look.color;
		if (look.colored)
		{
			const float t = scaled(values[n], look.range);
			if (t < 0) return;
			color = heatColor(0.25f + 0.75f * t);
		}
		for (int j = (int)floorf(py - r); j <= (int)floorf(py + r); j++)
			for (int i = (int)floorf(px - r); i <= (int)floorf(px + r); i++)
			{
				if (!a.has(i, j)) continue;
				const float far = sqrtf((i + 0.5f - px) * (i + 0.5f - px) + (j + 0.5f - py) * (j + 0.5f - py));
				float inner = look.radius + 0.5f - far, outer = r + 0.5f - far;
				inner = inner < 0 ? 0 : inner > 1 ? 1 : inner;
				outer = outer < 0 ? 0 : outer > 1 ? 1 : outer;
				if (outer > 0) atomicMax(&ink(i, j), inkOf((unsigned int)(n + 1), ring > 0 ? mixColors(background(), color, inner) : color, outer)); // later points are on top
			}
	}
	template <typename Number>
	smartCompute countPoints(smartView<Number> x, smartView<Number> y, smartView<Ink, smartWrite> ink, Plane plane)
	{
		const smartSize n = smartX();
		if (n >= x.size()) return;
		const double px = plane.px(x[n]), py = plane.py(y[n]);
		if (plane.r.has(px, py)) atomicAdd(&ink((smartSize)px, (smartSize)py), (Ink)1);
	}
	template <typename Number> // without x, the position in the array
	smartCompute inkLines(smartView<Number> x, smartView<Number> y, smartView<Ink, smartWrite> ink, Plane plane, float thick, uchar4 color)
	{
		const smartSize n = smartX();
		if (n + 1 >= y.size()) return;
		const bool numbered = x.size() == 0;
		inkLine(ink, plane.r, plane.px(numbered ? (Number)n : x[n]), plane.py(y[n]), plane.px(numbered ? (Number)(n + 1) : x[n + 1]), plane.py(y[n + 1]), thick, color);
	}
	template <typename Number>
	smartCompute inkBand(smartView<Number> x, smartView<Number> low, smartView<Number> high, smartView<Ink, smartWrite> ink, Plane plane, uchar4 color)
	{
		const smartSize n = smartX();
		if (n + 1 >= high.size()) return;
		const Rect &r = plane.r;
		const bool numbered = x.size() == 0, down = low.size() == 0; // without x, the position in the array. without low, 0
		double x0 = plane.px(numbered ? (Number)n : x[n]), x1 = plane.px(numbered ? (Number)(n + 1) : x[n + 1]);
		if (!(x1 > x0) || x1 < r.x || x0 > r.x + r.w) return;
		double a0 = plane.py(high[n]), a1 = plane.py(high[n + 1]), b0 = plane.py(down ? (Number)0 : low[n]), b1 = plane.py(down ? (Number)0 : low[n + 1]);
		if (b0 != b0) b0 = r.y + r.h; // 0 on a scale with logarithms
		if (b1 != b1) b1 = r.y + r.h;
		for (int i = (int)ceil((x0 < r.x ? r.x : x0) - 0.5); i + 0.5 < x1 && i < r.x + r.w; i++)
		{
			const double t = (i + 0.5 - x0) / (x1 - x0), a = a0 + (a1 - a0) * t, b = b0 + (b1 - b0) * t;
			double top = a < b ? a : b, bottom = a < b ? b : a;
			if (!(top == top)) return;
			top = top < r.y ? r.y : top; bottom = bottom > r.y + r.h ? r.y + r.h : bottom;
			for (int j = (int)ceil(top - 0.5); j + 0.5 < bottom; j++) if (r.has(i, j)) atomicMax(&ink(i, j), inkOf(1, color, 1));
		}
	}
	// bars around whole positions, or from edge to edge (first, first + step...)
	struct BarLook { Plane plane; double first, step; float offset, width; bool edges; uchar4 color; };
	template <typename Number>
	smartCompute inkBars(smartView<Number> values, smartView<Ink, smartWrite> ink, BarLook look)
	{
		const smartSize n = smartX();
		if (n >= values.size()) return;
		const Rect &r = look.plane.r;
		double x0, x1, top = look.plane.py(values[n]), base = look.plane.py(0);
		if (look.edges)
		{
			x0 = look.plane.px(look.first + n * look.step); x1 = look.plane.px(look.first + (n + 1) * look.step);
			if (x1 - x0 > 4) x1 -= 1; // a gap
		}
		else { x0 = look.plane.px((double)n) + look.offset; x1 = x0 + look.width; }
		if (!(top == top) || !(x1 > x0)) return;
		if (base != base) base = r.y + r.h;
		if (top > base) { const double t = top; top = base; base = t; }
		int i0 = (int)floor(x0 + 0.5), i1 = (int)floor(x1 + 0.5), j0 = (int)floor(top + 0.5), j1 = (int)floor(base + 0.5);
		if (i1 <= i0) i1 = i0 + 1;
		if (i0 < r.x) i0 = r.x;
		if (i1 > r.x + r.w) i1 = r.x + r.w;
		if (j0 < r.y) j0 = r.y;
		if (j1 > r.y + r.h) j1 = r.y + r.h;
		for (int j = j0; j < j1; j++) for (int i = i0; i < i1; i++) atomicMax(&ink(i, j), inkOf(1, look.color, 1));
	}

	// counts in blocks: each block for itself first
	const int binsAtMost = 256, elementsPerThread = 64;
	template <typename Number>
	smartCompute countValues(smartView<Number> data, smartView<unsigned int, smartWrite> counts, double low, double perUnit)
	{
		smartShared unsigned int mine[binsAtMost];
		smartTogether { mine[smartXlocal()] = 0; };
		smartTogether
		{
			const int bins = (int)counts.size();
			for (smartSize i = smartX() * elementsPerThread; i < (smartX() + 1) * elementsPerThread && i < data.size(); i++)
			{
				const double t = ((double)data[i] - low) * perUnit;
				if (t >= 0 && t <= bins) atomicAdd(&mine[(int)t < bins ? (int)t : bins - 1], 1u);
			}
		};
		smartTogether { if (smartXlocal() < counts.size() && mine[smartXlocal()] > 0) atomicAdd(&counts[smartXlocal()], mine[smartXlocal()]); };
	}
	template <typename Number, typename T>
	smartCompute toNumbers(smartView<T> from, smartView<Number, smartWrite> to) { if (smartX() < to.size()) to[smartX()] = (Number)from[smartX()]; }
	template <typename Number>
	smartCompute toLogs(smartView<Number> from, smartView<Number, smartWrite> to) { if (smartX() < to.size()) to[smartX()] = from[smartX()] > 0 ? log10f(from[smartX()]) : NAN; }

	// 2D data, or a slice of a volume. effect: strong values cover what is under them, weak ones do not
	struct MapLook { Plane plane; Range range; smartColors colors; smartAxis along; smartSize index; bool smooth, effect; int levels; };
	template <typename T>
	smartAnywhere float mapValue(const smartView<T> &data, const MapLook &look, double u, double v)
	{
		const bool ax = look.along == smartAlongX, ay = look.along == smartAlongY;
		const smartSize nu = ax ? data.sizeY() : data.sizeX(), nv = ax || ay ? data.sizeZ() : data.sizeY();
		if (!(u >= -0.5 && v >= -0.5 && u < nu - 0.5 && v < nv - 0.5)) return INFINITY; // outside
		if (look.smooth)
		{
			const float a = (float)u + 0.5f, b = (float)v + 0.5f, c = look.index + 0.5f;
			return smoothAt(data, ax ? Vector{c, a, b} : ay ? Vector{a, c, b} : Vector{a, b, c});
		}
		smartSize i = (smartSize)(u + 0.5), j = (smartSize)(v + 0.5);
		if (i >= nu) i = nu - 1; // just below 0.5, the sum is rounded up to 1
		if (j >= nv) j = nv - 1;
		return (float)(ax ? data(look.index, i, j) : ay ? data(i, look.index, j) : data(i, j, look.index));
	}
	template <typename T>
	smartCompute paintMap(smartView<T> data, smartView<uchar4, smartWrite> picture, MapLook look)
	{
		const Rect &r = look.plane.r;
		if (smartX() >= r.w || smartY() >= r.h) return;
		float t[3];
		for (int k = 0; k < (look.levels > 0 ? 3 : 1); k++) // for lines, also the pixel to the right and the one below
		{
			const double y = (smartY() + (k == 2) + 0.5) / r.h;
			const float v = mapValue(data, look, look.plane.x.back((smartX() + (k == 1) + 0.5) / r.w), look.plane.y.back(look.plane.down ? y : 1 - y));
			if (v == INFINITY) { if (k == 0) return; t[k] = t[0]; continue; }
			t[k] = scaled(v, look.range);
			if (look.levels > 0 && t[k] >= 0) t[k] = ((int)(t[k] * look.levels < look.levels - 1 ? t[k] * look.levels : look.levels - 1) + 0.5f) / look.levels;
		}
		uchar4 c = colorOf(t[0], look.colors);
		if (look.levels > 0 && (t[1] != t[0] || t[2] != t[0])) c = c.x * 2 + c.y * 5 + c.z < 8 * 90 ? make_uchar4(200, 200, 200, 255) : make_uchar4(20, 20, 20, 255);
		uchar4 &p = picture(r.x + smartX(), r.y + smartY());
		p = look.effect ? (t[0] < 0 ? p : mixColors(p, c, t[0])) : c;
	}
	template <typename Pixel>
	smartCompute paintBar(smartView<Pixel, smartWrite> picture, Rect r, smartColors colors, int levels, float start)
	{
		if (smartX() >= r.w || smartY() >= r.h) return;
		float t = 1 - (smartY() + 0.5f) / r.h;
		if (levels > 0) t = ((int)(t * levels) + 0.5f) / levels;
		picture(r.x + smartX(), r.y + smartY()) = colorOf(start + (1 - start) * t, colors);
	}

	// a volume, seen from anywhere, also from inside. cut: without the corner beyond this element
	template <typename T>
	smartCompute paintVolume(smartView<T> data, smartView<uchar4, smartWrite> picture, Rect r, Eye eye, VolumeStyle how, bool cut, Vector corner)
	{
		if (smartX() >= r.w || smartY() >= r.h) return;
		uchar4 &pixel = picture(r.x + smartX(), r.y + smartY());
		const float size[3] = {(float)data.sizeX(), (float)data.sizeY(), (float)data.sizeZ()};
		const float longest = size[0] > size[1] ? (size[0] > size[2] ? size[0] : size[2]) : (size[1] > size[2] ? size[1] : size[2]);
		const Vector from = eye.position * (longest * 0.5f) + Vector{size[0] * 0.5f, size[1] * 0.5f, size[2] * 0.5f}, along = eye.ray(smartX() + 0.5f, smartY() + 0.5f);
		if (!cut) { pixel = lookThrough(data, from, along, how); return; }

		const float f[3] = {from.x, from.y, from.z}, d[3] = {along.x, along.y, along.z};
		float in, out;
		int side;
		pixel = background();
		if (!crossBox(f, d, size, in, out, side)) return;
		// where the ray is inside of the corner that is gone
		float gone = in, back = out;
		int face = 2;
		const float c[3] = {corner.x, corner.y, corner.z};
		for (int a = 0; a < 3; a++)
		{
			if (fabsf(d[a]) < 1e-9f) { if (f[a] <= c[a]) back = -1; continue; }
			const float t = (c[a] - f[a]) / d[a];
			if (d[a] > 0) { if (t > gone) gone = t; } else if (t < back) { back = t; face = a; }
		}
		const bool opened = gone < back;
		if (opened && gone <= in) // it starts in the corner, so it sees the cut first
		{
			if (back >= out) return;
			const float v = scaled(smoothAt(data, from + along * back), how.range), light = face == 1 ? 1 : face == 0 ? 0.82f : 0.92f;
			if (v > 0.02f) { pixel = shade(colorOf(v, how.style == smartSurface ? smartGray : smartHeat), light); return; }
			in = back;
		}
		// the rest, as without a cut
		pixel = lookThrough(data, from + along * in, along, how);
	}

	////////////////////////////////////////////////////////////////////////////
	// land: a block of ground from -1 to 1, with water on it and layers in it. one ray for each pixel

	enum { groundPart, waterPart, wetPart, colorPart, layerPart }; // the planes of the data. from layerPart on: the tops of the layers below ground
	struct LandLook
	{
		float wide, deep;                 // half the size of the block
		float low, scale, floor;          // height h is at (h - low) * scale. floor: the lower side of the block
		float top;                        // nothing is higher
		bool water, wet, colored, cut;
		float cutX, cutZ;                 // the corner beyond this is gone
		int layers;
		Range range;
	};
	template <typename Number>
	smartAnywhere float landAt(const smartView<Number> &d, int part, float x, float z, const LandLook &look)
	{
		float u = (x / look.wide + 1) * 0.5f * (d.sizeX() - 1), v = (z / look.deep + 1) * 0.5f * (d.sizeY() - 1);
		u = u < 0 ? 0 : u > d.sizeX() - 1 ? (float)(d.sizeX() - 1) : u;
		v = v < 0 ? 0 : v > d.sizeY() - 1 ? (float)(d.sizeY() - 1) : v;
		const smartSize i = (smartSize)u < d.sizeX() - 2 ? (smartSize)u : d.sizeX() - 2, j = (smartSize)v < d.sizeY() - 2 ? (smartSize)v : d.sizeY() - 2;
		u -= i; v -= j;
		return (d(i, j, part) * (1 - u) + d(i + 1, j, part) * u) * (1 - v) + (d(i, j + 1, part) * (1 - u) + d(i + 1, j + 1, part) * u) * v;
	}
	template <typename Number>
	smartAnywhere float heightAt(const smartView<Number> &d, int part, float x, float z, const LandLook &look) { return (landAt(d, part, x, z, look) - look.low) * look.scale; }
	smartAnywhere inline Vector mixed(Vector a, Vector b, float t) { t = t < 0 ? 0 : t > 1 ? 1 : t; return a + (b - a) * t; }
	smartAnywhere inline Vector soilColor(int k) // the layers below ground
	{
		const float c[6][3] = {{0.30f, 0.21f, 0.12f}, {0.52f, 0.41f, 0.24f}, {0.36f, 0.27f, 0.22f}, {0.46f, 0.44f, 0.40f}, {0.27f, 0.28f, 0.31f}, {0.18f, 0.17f, 0.19f}};
		k = k > 5 ? 5 : k;
		return Vector{c[k][0], c[k][1], c[k][2]};
	}
	template <typename Number>
	smartCompute paintLand(smartView<Number> data, smartView<uchar4, smartWrite> picture, Rect r, Eye eye, LandLook look)
	{
		if (smartX() >= r.w || smartY() >= r.h) return;
		uchar4 &pixel = picture(r.x + smartX(), r.y + smartY());
		pixel = background();
		const Vector o = eye.position, d = eye.ray(smartX() + 0.5f, smartY() + 0.5f), sun = unit(Vector{-0.5f, 0.55f, 0.35f});
		const float from[3] = {o.x + look.wide, o.y - look.floor, o.z + look.deep}, along[3] = {d.x, d.y, d.z}, size[3] = {2 * look.wide, look.top - look.floor, 2 * look.deep};
		float in, out;
		int side;
		if (!crossBox(from, along, size, in, out, side)) return;
		const float small = 2 * look.wide / data.sizeX();
		float t = in + 1e-5f, before = t;
		bool wall = in > 0 && !(side == 1 && d.y < 0), hit = false; // it comes in through a side of the block, or from below
		for (int k = 0; k < 900 && t < out; k++)
		{
			const Vector p = o + d * t;
			if (look.cut && p.x > look.cutX && p.z > look.cutZ) // through the corner that is gone, up to its walls
			{
				const float tx = d.x < 0 ? (look.cutX - o.x) / d.x : 1e30f, tz = d.z < 0 ? (look.cutZ - o.z) / d.z : 1e30f, next = tx < tz ? tx : tz;
				side = tx < tz ? 0 : 2;
				t = (next > t ? next : t) + 1e-5f;
				before = t;
				wall = true;
				continue;
			}
			const float ground = heightAt(data, groundPart, p.x, p.z, look), water = look.water ? heightAt(data, waterPart, p.x, p.z, look) : ground, above = p.y - (water > ground ? water : ground);
			if (above < 0) { hit = true; break; }
			wall = false;
			before = t;
			const float least = 0.4f * small + 0.0008f * t;
			t += 0.35f * above > least ? 0.35f * above : least;
		}
		if (!hit) return;
		if (!wall)
			for (int k = 0; k < 10; k++)
			{
				const float middle = (before + t) / 2;
				const Vector p = o + d * middle;
				const float ground = heightAt(data, groundPart, p.x, p.z, look), water = look.water ? heightAt(data, waterPart, p.x, p.z, look) : ground;
				if (p.y < (water > ground ? water : ground)) t = middle; else before = middle;
			}
		const Vector p = o + d * t;
		const float ground = heightAt(data, groundPart, p.x, p.z, look), water = look.water ? heightAt(data, waterPart, p.x, p.z, look) : ground;
		Vector color;
		if (wall)
		{
			if (p.y > ground) color = Vector{0.06f, 0.20f, 0.34f}; // through the water
			else
			{
				int k = 0;
				float line = 1;
				for (int l = 0; l < look.layers; l++)
				{
					const float border = heightAt(data, layerPart + l, p.x, p.z, look);
					if (p.y < border) k = l + 1;
					if (fabsf(p.y - border) < 0.0025f) line = 0.6f;
				}
				color = soilColor(k);
				if (look.wet)
				{
					const float table = heightAt(data, wetPart, p.x, p.z, look);
					if (p.y < table) color = mixed(color, Vector{0.10f, 0.36f, 0.62f}, 0.5f);
					if (fabsf(p.y - table) < 0.004f) color = Vector{0.35f, 0.72f, 0.98f};
				}
				color = color * line;
			}
			color = color * (side == 0 ? 1.0f : side == 2 ? 0.85f : 0.5f);
		}
		else
		{
			const float e = small;
			const Vector n = unit(Vector{heightAt(data, groundPart, p.x - e, p.z, look) - heightAt(data, groundPart, p.x + e, p.z, look), 2 * e,
				heightAt(data, groundPart, p.x, p.z - e, look) - heightAt(data, groundPart, p.x, p.z + e, look)});
			float lit = dot(n, sun);
			lit = lit < 0 ? 0 : lit;
			float s = 2 * small;
			for (int k = 0; k < 50 && lit > 0; k++) // is there a hill between here and the sun?
			{
				const Vector q = Vector{p.x, (water > ground ? water : ground) + 0.002f, p.z} + sun * s;
				if (fabsf(q.x) > look.wide || fabsf(q.z) > look.deep || q.y > look.top) break;
				const float above = q.y - heightAt(data, groundPart, q.x, q.z, look);
				if (above < 0) lit *= 0.15f;
				if (above < 0) break;
				s += 0.5f * above > small ? 0.5f * above : small;
			}
			if (look.colored)
			{
				const uchar4 c = heatColor(scaled(landAt(data, colorPart, p.x, p.z, look), look.range));
				color = Vector{c.x / 255.0f, c.y / 255.0f, c.z / 255.0f} * (0.45f + 0.65f * lit);
			}
			else
			{
				const float height = look.top > 0 ? ground / look.top : 0;
				color = mixed(mixed(Vector{0.22f, 0.38f, 0.14f}, Vector{0.55f, 0.47f, 0.28f}, height * 1.5f), Vector{0.72f, 0.70f, 0.68f}, (height - 0.65f) * 3);
				color = mixed(color, Vector{0.40f, 0.35f, 0.30f}, (0.85f - n.y) * 4) * (0.35f + 0.9f * lit);
			}
			if (water > ground)
			{
				const Vector m = unit(Vector{heightAt(data, waterPart, p.x - e, p.z, look) - heightAt(data, waterPart, p.x + e, p.z, look), 2 * e,
					heightAt(data, waterPart, p.x, p.z - e, look) - heightAt(data, waterPart, p.x, p.z + e, look)});
				const float facing = -dot(m, d), back = facing > 0 ? 1 - facing : 1, mirror = back * back * back * back * back;
				const Vector mirrored = d + m * (2 * facing);
				float shine = dot(unit(mirrored), sun);
				shine = shine > 0 ? powf(shine, 80) * (lit > 0.1f ? 0.7f : 0) : 0;
				const float depth = (water - ground) / look.scale / (look.top / look.scale); // compared with all heights
				color = mixed(color, mixed(Vector{0.12f, 0.42f, 0.62f}, Vector{0.03f, 0.16f, 0.36f}, depth * 5) * (0.55f + 0.5f * (m.x * sun.x + m.y * sun.y + m.z * sun.z)), 0.45f + depth * 12);
				color = mixed(color, Vector{0.62f, 0.74f, 0.85f}, 0.75f * mirror) + Vector{shine, shine, shine};
			}
		}
		pixel = make_uchar4((unsigned char)(255 * (color.x > 1 ? 1 : color.x)), (unsigned char)(255 * (color.y > 1 ? 1 : color.y)), (unsigned char)(255 * (color.z > 1 ? 1 : color.z)), 255);
	}

	////////////////////////////////////////////////////////////////////////////
	// flows: arrows, and lines that follow the flow. u, v and w are how fast it goes in x, y and z

	struct Field
	{
		smartSize nx, ny, nz;
		smartAnywhere float longest() const { return (float)(nx > ny ? (nx > nz ? nx : nz) : (ny > nz ? ny : nz)); }
		smartAnywhere bool has(Vector p) const { return p.x >= -0.5f && p.y >= -0.5f && p.z >= -0.5f && p.x <= nx - 0.5f && p.y <= ny - 0.5f && p.z <= nz - 0.5f; }
		smartAnywhere Vector place(Vector p) const { return Vector{p.x + 0.5f - nx * 0.5f, p.y + 0.5f - ny * 0.5f, p.z + 0.5f - nz * 0.5f} * (2 / longest()); } // in the scene
		template <typename Number> smartAnywhere float at(const smartView<Number> &d, Vector p) const // between the elements
		{
			float f[3] = {p.x, p.y, p.z}, sum = 0;
			const smartSize n[3] = {nx, ny, nz};
			smartSize i[3];
			for (int a = 0; a < 3; a++)
			{
				f[a] = f[a] < 0 ? 0 : f[a] > n[a] - 1 ? (float)(n[a] - 1) : f[a];
				i[a] = (smartSize)f[a];
				if (i[a] > n[a] - 2 && i[a] > 0) i[a] = n[a] - 2;
				f[a] -= i[a];
			}
			for (int k = 0; k < 8; k++)
			{
				const float part = (k & 1 ? f[0] : 1 - f[0]) * (k & 2 ? f[1] : 1 - f[1]) * (k & 4 ? f[2] : 1 - f[2]);
				if (part > 0) sum += part * d[i[0] + (k & 1) + nx * (i[1] + (k >> 1 & 1) + ny * (i[2] + (k >> 2 & 1)))];
			}
			return sum;
		}
		template <typename Number> smartAnywhere Vector flowAt(const smartView<Number> &u, const smartView<Number> &v, const smartView<Number> &w, Vector p) const
		{
			return Vector{at(u, p), at(v, p), w.size() > 0 ? at(w, p) : 0};
		}
	};
	smartAnywhere inline float lengthOf(Vector v) { return sqrtf(dot(v, v)); }
	smartAnywhere inline float randomOf(unsigned int k) // from 0 to 1
	{
		k = (k ^ 61) ^ (k >> 16); k *= 9; k ^= k >> 4; k *= 0x27d4eb2d; k ^= k >> 15;
		return (k & 0xFFFFFF) / 16777216.0f;
	}
	// a bright head that runs along the line, with a tail behind it
	smartAnywhere inline float cometAt(float along, float time) { const float t = along - time; return 0.12f + 0.88f * (t - floorf(t)) * (t - floorf(t)); }

	template <typename Number>
	smartCompute findSpeed(smartView<Number> u, smartView<Number> v, smartView<Number> w, smartView<Number, smartWrite> speed)
	{
		const smartSize i = smartX();
		if (i < u.size()) speed[i] = lengthOf(Vector{u[i], v[i], w.size() > 0 ? w[i] : 0});
	}
	struct FlowLook { Plane plane; Field field; float fastest, time; bool arrows, colored; uchar4 color; };
	const int flowSpace = 26, flowSteps = 28; // pixels between two lines or arrows, and how long a line is
	template <typename Number>
	smartCompute inkFlow(smartView<Number> u, smartView<Number> v, smartView<Number> none, smartView<Ink, smartWrite> ink, FlowLook look)
	{
		const Rect &r = look.plane.r;
		const unsigned int seed = (unsigned int)(smartX() + 4096 * smartY());
		float x = r.x + (smartX() + (look.arrows ? 0.5f : randomOf(seed * 2))) * flowSpace, y = r.y + (smartY() + (look.arrows ? 0.5f : randomOf(seed * 2 + 1))) * flowSpace;
		const float down = look.plane.down ? 1.0f : -1.0f, start = randomOf(seed + 77777);
		for (int k = 0; k < (look.arrows ? 1 : flowSteps); k++)
		{
			float dx = 0, dy = 0, speed = 0, step = look.arrows ? 0 : 1.5f;
			for (int half = 0; half < 2; half++) // the second time with the flow in the middle of the step
			{
				const double tx = (x + dx * step - r.x) / r.w, ty = (y + dy * step - r.y) / r.h;
				const Vector p = {(float)look.plane.x.back(tx), (float)look.plane.y.back(look.plane.down ? ty : 1 - ty), 0};
				if (!look.field.has(p)) return;
				const Vector f = look.field.flowAt(u, v, none, p);
				speed = lengthOf(f);
				if (!(speed > look.fastest * 1e-4f)) return; // also NaN
				dx = f.x / speed; dy = f.y / speed * down;
			}
			const float t = speed / look.fastest;
			const uchar4 color = look.colored ? heatColor(0.25f + 0.75f * (t > 1 ? 1 : t)) : look.color;
			if (look.arrows)
			{
				const float half = flowSpace * 0.45f * (t > 1 ? 1 : t), head = half * 0.7f;
				const float ex = x + dx * half, ey = y + dy * half;
				inkLine(ink, r, x - dx * half, y - dy * half, ex, ey, 1.6f, color);
				inkLine(ink, r, ex, ey, ex - (dx + 0.6f * dy) * head, ey - (dy - 0.6f * dx) * head, 1.6f, color);
				inkLine(ink, r, ex, ey, ex - (dx - 0.6f * dy) * head, ey - (dy + 0.6f * dx) * head, 1.6f, color);
				return;
			}
			inkLine(ink, r, x, y, x + dx * 3, y + dy * 3, 1.6f, color, cometAt((float)k / flowSteps + start, look.time));
			x += dx * 3; y += dy * 3;
		}
	}

	////////////////////////////////////////////////////////////////////////////
	// solid things in 3D: for each pixel, the nearest wins. so balls, meshes and flows can be in one scene

	struct SolidLook { Eye eye; int w, h; Range range; bool colored; uchar4 color; };
	smartAnywhere inline uchar4 solidColor(const SolidLook &look, float value) { return look.colored ? heatColor(0.25f + 0.75f * scaled(value, look.range)) : look.color; }
	__device__ inline void inkSolid(const smartView<unsigned long long, smartWrite> &nearest, const SolidLook &look, int x, int y, float depth, uchar4 c)
	{
		if (x < 0 || y < 0 || x >= look.w || y >= look.h) return;
		unsigned int bits;
		memcpy(&bits, &depth, sizeof(bits));
		atomicMin(&nearest[x + (smartSize)look.w * y], (unsigned long long)bits << 32 | (unsigned int)c.x << 16 | (unsigned int)c.y << 8 | c.z);
	}
	__device__ inline void inkSolidLine(const smartView<unsigned long long, smartWrite> &nearest, const SolidLook &look, Vector a, Vector b, uchar4 color)
	{
		float ax, ay, az, bx, by, bz;
		if (!look.eye.project(a, ax, ay, az) || !look.eye.project(b, bx, by, bz)) return;
		const float long_ = fabsf(bx - ax) > fabsf(by - ay) ? fabsf(bx - ax) : fabsf(by - ay);
		if (!(long_ < 2000)) return;
		const int steps = (int)long_ + 1;
		for (int k = 0; k <= steps; k++)
		{
			const float t = (float)k / steps, x = ax + (bx - ax) * t, y = ay + (by - ay) * t, z = az + (bz - az) * t;
			for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) inkSolid(nearest, look, (int)floorf(x) + i, (int)floorf(y) + j, z, color);
		}
	}
	// a, b, c with their normals and values. seen from both sides
	__device__ inline void inkTriangle(const smartView<unsigned long long, smartWrite> &nearest, const SolidLook &look, const Vector *p, const Vector *normals, const float *values)
	{
		float x[3], y[3], z[3];
		for (int k = 0; k < 3; k++) if (!look.eye.project(p[k], x[k], y[k], z[k]) || !(z[k] > 0.01f)) return;
		const float area = (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0]);
		if (!(fabsf(area) > 1e-9f)) return;
		float low[2] = {x[0], y[0]}, high[2] = {x[0], y[0]};
		for (int k = 1; k < 3; k++)
		{
			low[0] = x[k] < low[0] ? x[k] : low[0]; high[0] = x[k] > high[0] ? x[k] : high[0];
			low[1] = y[k] < low[1] ? y[k] : low[1]; high[1] = y[k] > high[1] ? y[k] : high[1];
		}
		if (high[0] < 0 || high[1] < 0 || low[0] > look.w || low[1] > look.h) return;
		const int i0 = low[0] < 0 ? 0 : (int)low[0], j0 = low[1] < 0 ? 0 : (int)low[1];
		const int i1 = high[0] > look.w - 1 ? look.w - 1 : (int)high[0], j1 = high[1] > look.h - 1 ? look.h - 1 : (int)high[1];
		for (int j = j0; j <= j1; j++)
			for (int i = i0; i <= i1; i++)
			{
				const float px = i + 0.5f, py = j + 0.5f;
				float part[3] = {((x[1] - px) * (y[2] - py) - (y[1] - py) * (x[2] - px)) / area, ((x[2] - px) * (y[0] - py) - (y[2] - py) * (x[0] - px)) / area, 0};
				part[2] = 1 - part[0] - part[1];
				if (part[0] < -1e-4f || part[1] < -1e-4f || part[2] < -1e-4f) continue;
				const float depth = 1 / (part[0] / z[0] + part[1] / z[1] + part[2] / z[2]);
				Vector n = {0, 0, 0};
				float value = 0;
				for (int k = 0; k < 3; k++) { const float share = part[k] / z[k] * depth; n = n + normals[k] * share; value += values[k] * share; }
				n = unit(n);
				float facing = dot(n, look.eye.ray(px, py));
				if (facing > 0) n = n * -1.0f; else facing = -facing;
				if (!(facing == facing)) facing = 0.5f;
				inkSolid(nearest, look, i, j, depth, shade(solidColor(look, value), 0.15f + 0.6f * facing + 0.25f * (n.y == n.y ? 0.5f + 0.5f * n.y : 0.5f)));
			}
	}
	smartAnywhere inline Vector across(Vector a, Vector b) { return Vector{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

	template <typename Number>
	smartCompute toZero(smartView<Number, smartWrite> a) { if (smartX() < a.size()) a[smartX()] = 0; }
	template <typename P, typename Three, typename Number> // normals of the points: the sum of their triangles
	smartCompute addNormals(smartView<P> points, smartView<Three> triangles, smartView<Number, smartWrite> normals)
	{
		if (smartX() >= triangles.size()) return;
		const Three t = triangles[smartX()];
		const smartSize n = points.size(), at[3] = {t.x, t.y, t.z};
		Vector p[3];
		for (int k = 0; k < 3; k++) { if (at[k] < 0 || at[k] >= n) return; p[k] = Vector{points[at[k]].x, points[at[k]].y, points[at[k]].z}; }
		const Vector normal = across(p[1] - p[0], p[2] - p[0]);
		if (!(dot(normal, normal) >= 0)) return;
		for (int k = 0; k < 3; k++) { atomicAdd(&normals[at[k] * 3], normal.x); atomicAdd(&normals[at[k] * 3 + 1], normal.y); atomicAdd(&normals[at[k] * 3 + 2], normal.z); }
	}
	template <typename P, typename Three, typename Number> // without triangles, 3 points after each other are one
	smartCompute inkMesh(smartView<P> points, smartView<Three> triangles, smartView<Number> normals, smartView<Number> values, smartView<unsigned long long, smartWrite> nearest, SolidLook look)
	{
		const smartSize i = smartX(), n = points.size();
		const bool listed = triangles.size() > 0;
		if (i >= (listed ? triangles.size() : n / 3)) return;
		const smartSize at[3] = {listed ? triangles[i].x : i * 3, listed ? triangles[i].y : i * 3 + 1, listed ? triangles[i].z : i * 3 + 2};
		Vector p[3], normal[3];
		float value[3] = {0, 0, 0};
		for (int k = 0; k < 3; k++)
		{
			if (at[k] < 0 || at[k] >= n) return;
			p[k] = Vector{points[at[k]].x, points[at[k]].y, points[at[k]].z};
			if (listed) normal[k] = Vector{normals[at[k] * 3], normals[at[k] * 3 + 1], normals[at[k] * 3 + 2]};
			if (look.colored) value[k] = values[at[k]];
		}
		if (!listed) normal[0] = normal[1] = normal[2] = across(p[1] - p[0], p[2] - p[0]);
		for (int k = 0; k < 3; k++) if (dot(normal[k], normal[k]) > 0) normal[k] = unit(normal[k]);
		inkTriangle(nearest, look, p, normal, value);
	}

	// where 3D data crosses a level, as triangles. like marching cubes, but each cube is cut into 6 tetrahedra: this needs no tables.
	// i, j and k start at -1: what is outside of the data is below the level, so that the surface is closed
	template <typename T, typename Use>
	__device__ void marchCell(const smartView<T> &data, smartSize i, smartSize j, smartSize k, float level, const Use &use)
	{
		float value[8];
		bool out[8], in[8];
		int inside = 0;
		for (int c = 0; c < 8; c++)
		{
			const smartSize x = i + (c & 1), y = j + (c >> 1 & 1), z = k + (c >> 2 & 1);
			out[c] = x < 0 || y < 0 || z < 0 || x >= data.sizeX() || y >= data.sizeY() || z >= data.sizeZ();
			value[c] = out[c] ? 0 : (float)data(x, y, z);
			if (value[c] != value[c]) out[c] = true; // NaN
			in[c] = !out[c] && value[c] >= level;
			inside += in[c];
		}
		if (inside == 0 || inside == 8) return;
		const unsigned char parts[6][2] = {{1, 3}, {3, 2}, {2, 6}, {6, 4}, {4, 5}, {5, 1}}; // all have the corners 0 and 7
		for (int t = 0; t < 6; t++)
		{
			const int corner[4] = {0, parts[t][0], parts[t][1], 7};
			int yes[4], no[4], a = 0, b = 0;
			for (int c = 0; c < 4; c++) if (in[corner[c]]) yes[a++] = corner[c]; else no[b++] = corner[c];
			if (a == 0 || b == 0) continue;
			int from[4], to[4], count = 0; // the edges that cross the level, around the cut
			if (a == 1) for (; count < 3; count++) { from[count] = yes[0]; to[count] = no[count]; }
			else if (b == 1) for (; count < 3; count++) { from[count] = yes[count]; to[count] = no[0]; }
			else { count = 4; from[0] = from[1] = yes[0]; from[2] = from[3] = yes[1]; to[0] = to[3] = no[0]; to[1] = to[2] = no[1]; }
			Vector p[4];
			bool edge = false;
			for (int c = 0; c < count; c++)
			{
				const int f = from[c], g = to[c];
				const float far = out[g] ? 0 : (value[f] - level) / (value[f] - value[g]);
				edge = edge || out[g];
				p[c] = Vector{i + (f & 1) + ((g & 1) - (f & 1)) * far, j + (f >> 1 & 1) + ((g >> 1 & 1) - (f >> 1 & 1)) * far, k + (f >> 2 & 1) + ((g >> 2 & 1) - (f >> 2 & 1)) * far};
			}
			for (int c = 0; c + 2 < count; c++) use(data, p[0], p[c + 1], p[c + 2], edge);
		}
	}
	template <typename Point, typename Counter>
	struct KeepTriangles
	{
		smartView<Point, smartWrite> to;
		smartView<Counter, smartWrite> count;
		Field field;
		template <typename T> __device__ void operator()(const smartView<T> &, Vector a, Vector b, Vector c, bool) const
		{
			const smartSize at = (smartSize)atomicAdd(&count[0], (Counter)1) * 3;
			if (at + 3 > to.size()) return; // the first time, they are only counted
			const Vector p[3] = {field.place(a), field.place(b), field.place(c)};
			for (int k = 0; k < 3; k++) to[at + k] = make_float3(p[k].x, p[k].y, p[k].z);
		}
	};
	template <typename Number>
	struct InkTriangles
	{
		smartView<unsigned long long, smartWrite> nearest;
		smartView<Number> values; // colors
		Field field;
		SolidLook look;
		template <typename T> __device__ void operator()(const smartView<T> &data, Vector a, Vector b, Vector c, bool edge) const
		{
			const Vector at[3] = {a, b, c}, p[3] = {field.place(a), field.place(b), field.place(c)}, flat = unit(across(p[1] - p[0], p[2] - p[0]));
			Vector normal[3];
			float value[3] = {0, 0, 0};
			for (int k = 0; k < 3; k++)
			{
				normal[k] = flat;
				const Vector q = at[k] + Vector{0.5f, 0.5f, 0.5f};
				if (!edge)
				{
					const Vector g = {smoothAt(data, q - Vector{1, 0, 0}) - smoothAt(data, q + Vector{1, 0, 0}), smoothAt(data, q - Vector{0, 1, 0}) - smoothAt(data, q + Vector{0, 1, 0}), smoothAt(data, q - Vector{0, 0, 1}) - smoothAt(data, q + Vector{0, 0, 1})};
					if (dot(g, g) > 0) normal[k] = unit(g);
				}
				if (look.colored) value[k] = field.at(values, at[k]);
			}
			inkTriangle(nearest, look, p, normal, value);
		}
	};
	template <typename T, typename Use>
	smartCompute march(smartView<T> data, float level, Use use)
	{
		if (smartX() <= data.sizeX() && smartY() <= data.sizeY() && smartZ() <= data.sizeZ()) marchCell(data, smartX() - 1, smartY() - 1, smartZ() - 1, level, use);
	}

	struct SolidFlow { Field field; float fastest, time; bool arrows; int across; };
	template <typename Number>
	smartCompute inkSolidFlow(smartView<Number> u, smartView<Number> v, smartView<Number> w, smartView<unsigned long long, smartWrite> nearest, SolidFlow flow, SolidLook look)
	{
		const Field &f = flow.field;
		const float longest = f.longest(), space = longest / flow.across;
		const unsigned int n = (unsigned int)smartX();
		if (flow.arrows)
		{
			const Vector p = {(smartX() + 0.5f) * space - 0.5f, (smartY() + 0.5f) * space - 0.5f, (smartZ() + 0.5f) * space - 0.5f};
			if (!f.has(p)) return;
			const Vector d = f.flowAt(u, v, w, p);
			const float speed = lengthOf(d);
			if (!(speed > flow.fastest * 1e-3f)) return;
			const Vector along = d * (1 / speed), middle = f.place(p), side = unit(across(along, look.eye.forward));
			const float half = 0.9f / flow.across * (speed / flow.fastest > 1 ? 1 : speed / flow.fastest);
			const Vector end = middle + along * half, back = end - along * (half * 0.6f);
			const uchar4 color = solidColor(look, speed);
			inkSolidLine(nearest, look, middle - along * half, end, color);
			inkSolidLine(nearest, look, end, back + side * (half * 0.35f), color);
			inkSolidLine(nearest, look, end, back - side * (half * 0.35f), color);
			return;
		}
		const int steps = 70;
		Vector p = {randomOf(n * 3) * f.nx - 0.5f, randomOf(n * 3 + 1) * f.ny - 0.5f, randomOf(n * 3 + 2) * f.nz - 0.5f};
		const float start = randomOf(n + 55555), step = longest * 0.008f;
		for (int k = 0; k < steps; k++)
		{
			Vector d = f.flowAt(u, v, w, p);
			float speed = lengthOf(d);
			if (!(speed > flow.fastest * 1e-4f)) return;
			d = f.flowAt(u, v, w, p + d * (step / 2 / speed)); // the flow in the middle of the step
			speed = lengthOf(d);
			if (!(speed > flow.fastest * 1e-4f)) return;
			const Vector next = p + d * (step / speed);
			if (!f.has(next)) return;
			const float light = cometAt((float)k / steps + start, flow.time);
			if (light > 0.3f) inkSolidLine(nearest, look, f.place(p), f.place(next), mixColors(background(), solidColor(look, speed), light)); // the dark end would hide what is behind it
			p = next;
		}
	}
	template <typename Pixel, typename Number>
	smartCompute pasteSolid(smartView<Number> nearest, smartView<Pixel, smartWrite> picture, Rect r)
	{
		if (smartX() >= r.w || smartY() >= r.h) return;
		const Number v = nearest[smartX() + r.w * smartY()];
		if (v != nothing) picture(r.x + smartX(), r.y + smartY()) = make_uchar4((unsigned char)(v >> 16 & 255), (unsigned char)(v >> 8 & 255), (unsigned char)(v & 255), 255);
	}

	////////////////////////////////////////////////////////////////////////////
	// from one picture to the next. the inner one is as large as r, and gets clearer or fades

	template <typename Pixel>
	smartCompute passOver(smartView<Pixel> outer, smartView<Pixel> inner, smartView<Pixel, smartWrite> picture, float x, float y, float w, float h, float covers, int top)
	{
		const smartSize i = smartX(), j = smartY();
		if (i >= picture.sizeX() || j >= picture.sizeY() || j < top) return; // the names of the views stay
		const float u = (i + 0.5f - x) / w, v = (j + 0.5f - y) / h;
		const Pixel under = outer(i, j);
		picture(i, j) = u >= 0 && v >= 0 && u < 1 && v < 1 ? mixColors(under, inner((smartSize)(u * picture.sizeX()), top + (smartSize)(v * (picture.sizeY() - top))), covers) : under;
	}

	// a finished picture, in a panel
	template <typename Pixel>
	smartCompute paintPicture(smartView<Pixel> from, smartView<Pixel, smartWrite> picture, Plane plane)
	{
		const Rect &r = plane.r;
		if (smartX() >= r.w || smartY() >= r.h) return;
		const smartSize i = (smartSize)floor(plane.x.back((smartX() + 0.5) / r.w) + 0.5), j = (smartSize)floor(plane.y.back((smartY() + 0.5) / r.h) + 0.5);
		if (i >= 0 && j >= 0 && i < from.sizeX() && j < from.sizeY()) picture(r.x + smartX(), r.y + smartY()) = from(i, j);
	}

	////////////////////////////////////////////////////////////////////////////
	// text and boxes. they are collected on the CPU, and drawn by kernels in this order: boxes, keys, strokes, letters

	struct Box { Rect r; uchar4 color; float covers; };
	struct Stroke { float x0, y0, x1, y1, thick; uchar4 color; };
	struct Glyph { int x, y; unsigned char shape[5]; uchar4 color; };

	template <typename B>
	smartCompute drawBoxes(smartView<B> boxes, smartView<uchar4, smartWrite> picture)
	{
		if (smartX() >= boxes.size()) return;
		const B &b = boxes[smartX()];
		for (int j = b.r.y < 0 ? 0 : b.r.y; j < b.r.y + b.r.h && j < picture.sizeY(); j++)
			for (int i = b.r.x < 0 ? 0 : b.r.x; i < b.r.x + b.r.w && i < picture.sizeX(); i++) picture(i, j) = mixColors(picture(i, j), b.color, b.covers);
	}
	template <typename S>
	smartCompute inkStrokes(smartView<S> strokes, smartView<Ink, smartWrite> ink, Rect r)
	{
		if (smartX() >= strokes.size()) return;
		const S &s = strokes[smartX()];
		inkLine(ink, r, s.x0, s.y0, s.x1, s.y1, s.thick, s.color);
	}
	template <typename G>
	smartCompute drawGlyphs(smartView<G> glyphs, smartView<uchar4, smartWrite> picture)
	{
		if (smartX() >= glyphs.size()) return;
		const G &g = glyphs[smartX()];
		for (int j = 0; j < 16; j++)
			for (int i = 0; i < 10; i++)
				if ((g.shape[i / 2] >> (j / 2) & 1) && g.x + i >= 0 && g.y + j >= 0 && g.x + i < picture.sizeX() && g.y + j < picture.sizeY()) picture(g.x + i, g.y + j) = g.color;
	}

	enum { letterWide = 12, lineHigh = 20 };
	inline int textWide(const std::string &s) { return (int)s.size() * letterWide; }

	// an array on the current GPU that grows if needed
	template <typename T> struct Buffer
	{
		smartMemory<T> memory;
		smartMemory<T> room(smartSize n)
		{
			if (memory.size() < n || memory.device() != smartCurrentDevice()) { auto fresh = smartOwn<T>(n + n / 2); swap(memory, fresh); }
			return memory.slice(0, n);
		}
		smartMemory<T> with(const std::vector<T> &v) { auto part = room((smartSize)v.size()); part = v; return part; }
	};

	// the picture of a page, and everything that is needed to draw it
	struct Painter
	{
		smartMemory<uchar4> picture;
		smartMemory<Ink> ink;
		std::vector<Box> under, boxes, keys;
		std::vector<Stroke> strokes;
		std::vector<Glyph> glyphs;
		Buffer<Box> boxBuffer;
		Buffer<Stroke> strokeBuffer;
		Buffer<Glyph> glyphBuffer;
		double time = 0, seconds = 0; // for what moves by itself. seconds: since the last picture, 0 if nothing moves

		void prepare(smartSize w, smartSize h)
		{
			if (picture.sizeX() != w || picture.sizeY() != h || picture.device() != smartCurrentDevice())
			{
				auto p = smartOwn<uchar4>(w, h);
				auto i = smartOwn<Ink>(w, h);
				swap(picture, p); swap(ink, i);
			}
			fill(Rect{0, 0, (int)w, (int)h}, make_uchar4(34, 34, 42, 255));
		}
		void fill(Rect r, uchar4 c) { if (r.w > 0 && r.h > 0) smartLaunch(fillPart<uchar4>, {r.w, r.h}, picture, r, c); }
		void apply(Rect r, float strength = 1) { smartLaunch(useInk<uchar4>, {r.w, r.h}, ink, picture, r, strength); }
		void draw(std::vector<Box> &b) { if (!b.empty()) { auto list = boxBuffer.with(b); smartLaunch(drawBoxes<Box>, list.size(), list, picture); b.clear(); } }
		void drawStrokes(Rect r)
		{
			if (strokes.empty()) return;
			auto list = strokeBuffer.with(strokes);
			smartLaunch(inkStrokes<Stroke>, list.size(), list, ink, r);
			apply(r);
			strokes.clear();
		}
		void drawText()
		{
			if (glyphs.empty()) return;
			auto list = glyphBuffer.with(glyphs);
			smartLaunch(drawGlyphs<Glyph>, list.size(), list, picture);
			glyphs.clear();
		}
		void write(int x, int y, const std::string &text, uchar4 color)
		{
			for (char c : text)
			{
				if (c != ' ')
				{
					Glyph g = {x, y, {}, color};
					memcpy(g.shape, letter(c), 5);
					glyphs.push_back(g);
				}
				x += letterWide;
			}
		}
	};
	inline uchar4 strongText() { return make_uchar4(0xef, 0xef, 0xef, 255); }
	inline uchar4 weakText() { return make_uchar4(0xa6, 0xa6, 0xae, 255); }

	// 1500 is 1500, 25000 is 25K
	inline std::string shortNumber(double v)
	{
		char text[40];
		const double a = fabs(v);
		if (a < 1e-300) return "0";
		if (a >= 1e15 || a < 1e-4) { snprintf(text, sizeof(text), "%.3g", v); return text; }
		const double unit = a >= 1e12 ? 1e12 : a >= 1e9 ? 1e9 : a >= 1e6 ? 1e6 : a >= 1e4 ? 1e3 : 1;
		snprintf(text, sizeof(text), "%.4g%s", v / unit, unit == 1e12 ? "T" : unit == 1e9 ? "B" : unit == 1e6 ? "M" : unit == 1e3 ? "K" : "");
		return text;
	}
	struct Tick { double value; std::string text; };
	// round numbers of a scale, at most about count
	inline std::vector<Tick> ticksOf(const Direction &s, int count)
	{
		std::vector<Tick> ticks;
		const double range = s.high - s.low;
		if (!(range > 0) || !(range < 1e300)) return ticks;
		if (count < 2) count = 2;
		if (s.logs && range >= 1.5)
		{
			const int step = (int)ceil(range / count);
			for (int p = (int)ceil(s.low / step - 1e-9) * step; p <= s.high + 1e-9; p += step) ticks.push_back({pow(10, p), shortNumber(pow(10, p))});
			return ticks;
		}
		const double low = s.logs ? pow(10, s.low) : s.low, high = s.logs ? pow(10, s.high) : s.high, rough = (high - low) / count;
		double step = pow(10, floor(log10(rough)));
		step *= rough / step > 5 ? 10 : rough / step > 2 ? 5 : rough / step > 1 ? 2 : 1;
		for (double k = ceil(low / step - 1e-9); k * step <= high + step * 1e-9 && ticks.size() < 100; k++)
		{
			std::string text = shortNumber(k * step);
			if (!ticks.empty() && ticks.back().text == text) { char more[40]; snprintf(more, sizeof(more), "%.9g", k * step); text = more; } // far zoomed in
			ticks.push_back({k * step, text});
		}
		return ticks;
	}

	////////////////////////////////////////////////////////////////////////////
	// the data of a layer

	template <typename M> struct IsVector : std::false_type {};
	template <typename T> struct IsVector<std::vector<T>> : std::true_type {};
	template <typename M> struct IsData : std::false_type {};
	template <typename T, int location> struct IsData<smartMemory<T, location>> : std::true_type {};
	template <typename T> struct IsData<std::vector<T>> : std::true_type {};
	template <typename M> struct HasNumbers : std::false_type {};
	template <typename T, int location> struct HasNumbers<smartMemory<T, location>> : std::is_arithmetic<T> {};
	template <typename T> struct HasNumbers<std::vector<T>> : std::is_arithmetic<T> {};
	template <typename M> using NeedsData = typename std::enable_if<IsData<typename std::decay<M>::type>::value>::type;

	struct Exchange { const char *a, *b; size_t bytes; }; // two arrays that were swapped

	// an array that is looked at. a temporary one is taken over
	template <typename T, int location> struct Watched
	{
		smartMemory<T, location> owned;
		smartMemory<const T, location> seen;
		smartMemory<T> copy; // if it is not on the GPU that draws

		explicit Watched(const smartMemory<T, location> &m) : seen(m.peek()) {}
		explicit Watched(const smartMemory<const T, location> &m) : seen(m.peek()) {}
		explicit Watched(smartMemory<T, location> &&m) : owned(std::move(m)), seen(owned.peek()) {}
		void follow(const Exchange &x) // what looked at one of the two, or at a part of it, looks at the other now
		{
			const char *p = (const char *)seen.data();
			if (p == NULL || seen.size() == 0) return;
			const std::less<const char *> before;
			const char *to = !before(p, x.a) && before(p, x.a + x.bytes) ? x.b + (p - x.a) : !before(p, x.b) && before(p, x.b + x.bytes) ? x.a + (p - x.b) : NULL;
			if (to == NULL) return;
			smartMemory<const T, location> other((const T *)to, seen.sizeX(), seen.sizeY(), seen.sizeZ(), seen.sizeW(), seen.device());
			swap(seen, other);
		}
		smartMemory<const T> here()
		{
			if constexpr (location == smartDevice || location == smartUnified)
				if (seen.device() == smartCurrentDevice())
				{
					beforeUsing<location>();
					return smartMemory<const T>(seen.data(), seen.sizeX(), seen.sizeY(), seen.sizeZ(), seen.sizeW(), seen.device());
				}
			if (copy.size() > 0 && copy.device() != smartCurrentDevice()) copy.clean();
			beforeReading<location>();
			copy = seen;
			return copy.peek();
		}
	};
	template <typename T, int location> std::shared_ptr<Watched<typename std::remove_const<T>::type, location>> watch(const smartMemory<T, location> &m)
	{
		return std::make_shared<Watched<typename std::remove_const<T>::type, location>>(m);
	}
	template <typename T, int location> std::shared_ptr<Watched<typename std::remove_const<T>::type, location>> watch(smartMemory<T, location> &&m)
	{
		if constexpr (std::is_const<T>::value) return std::make_shared<Watched<typename std::remove_const<T>::type, location>>((const smartMemory<T, location> &)m);
		else return m.owns() ? std::make_shared<Watched<T, location>>(std::move(m)) : std::make_shared<Watched<T, location>>((const smartMemory<T, location> &)m);
	}

	template <typename T> auto watch(const std::vector<T> &v) // a copy
	{
		auto m = smartOwn<T, smartHost>((smartSize)v.size());
		if (!v.empty()) m = v;
		return watch(std::move(m));
	}

	// numbers of any type, as float on the GPU that draws
	class Numbers
	{
		std::function<smartMemory<const float>()> load;
		std::function<void(const Exchange &)> track;
		smartMemory<float> logs;
		smartSize n = 0;
	public:
		Numbers() {}
		template <typename M, typename = NeedsData<M>> explicit Numbers(M &&m)
		{
			if constexpr (IsVector<typename std::decay<M>::type>::value) copyOf(m);
			else look(std::forward<M>(m));
		}
		smartSize size() const { return n; }
		void follow(const Exchange &x) const { if (track) track(x); }
		smartMemory<const float> here() const { return load ? load() : smartMemory<const float>(NULL, 0, 1, 1, 1, smartCurrentDevice()); }
		// the smallest and largest, or their logarithms
		void range(bool asLogs, double &low, double &high)
		{
			if (n == 0) return;
			const smartMemory<const float> v = here();
			smartStats s;
			if (asLogs)
			{
				if (logs.size() != n || logs.device() != v.device()) { auto fresh = smartOwn<float>(n); swap(logs, fresh); }
				smartLaunch(toLogs<float>, n, v, logs);
				s = smartMeasure(logs);
			}
			else s = smartMeasure(v);
			if (s.count == 0) return;
			if (s.low < low) low = s.low;
			if (s.high > high) high = s.high;
		}
	private:
		template <typename T> void copyOf(const std::vector<T> &v)
		{
			auto copy = std::make_shared<std::vector<float>>(v.begin(), v.end());
			auto here = std::make_shared<smartMemory<float>>();
			n = (smartSize)v.size();
			load = [copy, here] {
				if (here->size() == 0 || here->device() != smartCurrentDevice()) { auto fresh = smartOwn<float>((smartSize)copy->size()); fresh = *copy; swap(*here, fresh); }
				return here->peek();
			};
		}
		template <typename M> void look(M &&m)
		{
			auto data = watch(std::forward<M>(m));
			typedef typename std::remove_const<typename std::remove_pointer<decltype(data->seen.data())>::type>::type T;
			static_assert(std::is_arithmetic<T>::value, "Smart CUDA: a chart needs numbers. for points in 3D, use points() or balls()");
			n = data->seen.size();
			track = [data](const Exchange &x) { data->follow(x); };
			if constexpr (std::is_same<T, float>::value) load = [data] { return data->here(); };
			else
			{
				auto converted = std::make_shared<smartMemory<float>>();
				load = [data, converted] {
					const smartMemory<const T> from = data->here();
					if (converted->size() == 0 || converted->device() != from.device()) { auto fresh = smartOwn<float>(from.size()); swap(*converted, fresh); }
					smartLaunch((toNumbers<float, T>), from.size(), from, *converted);
					return converted->peek();
				};
			}
		}
	};

	// what the mouse and the keys did since the last picture
	struct PageInput
	{
		double x = -1, y = -1, scroll = 0, seconds = 0;
		bool left = false, right = false; // buttons
		bool does[smartActions] = {};     // which actions the keys ask for
	};
	struct PageCursor { smartSize shape[3] = {0, 0, 0}, at[3] = {0, 0, 0}; }; // the point that all slices of a page go through

	////////////////////////////////////////////////////////////////////////////
	// a pipeline as boxes and arrows, with a small picture of each layer

	template <typename T> class PipelinePlan
	{
		smartPipeline<T> &p;
		std::vector<int> column, row;
		int columns = 0, rows = 1;
		std::vector<Rect> boxes;

		static void piece(Painter &to, double x0, double y0, double x1, double y1) { to.strokes.push_back({(float)x0, (float)y0, (float)x1, (float)y1, 1.6f, make_uchar4(130, 130, 145, 255)}); }
		static void curve(Painter &to, double x0, double y0, double x1, double y1) // leaves and arrives level
		{
			const int steps = 16;
			for (int k = 0; k < steps; k++)
			{
				auto x = [&](double t) { return x0 + (x1 - x0) * (1.5 * t * (1 - t) * (1 - t) + 1.5 * t * t * (1 - t) + t * t * t); };
				auto y = [&](double t) { return y0 + (y1 - y0) * t * t * (3 - 2 * t); };
				piece(to, x((double)k / steps), y((double)k / steps), x((k + 1.0) / steps), y((k + 1.0) / steps));
			}
		}
	public:
		explicit PipelinePlan(smartPipeline<T> &_p) : p(_p)
		{
			// a stage is one column after the last of its inputs, and as high as they are on average
			const int n = p.size() + 1;
			column.assign(n, 0); row.assign(n, 0);
			for (int i = 0; i < n; i++) for (int from : p.reads(i)) if (column[from] + 1 > column[i]) column[i] = column[from] + 1;
			for (int i = 0; i < n; i++)
			{
				if (!p.reads(i).empty()) { if (column[i] + 1 > columns) columns = column[i] + 1; continue; }
				int first = -1; // an input is right before its first reader
				for (int k = 0; k < n; k++) for (int from : p.reads(k)) if (from == i && (first < 0 || column[k] < first)) first = column[k];
				column[i] = first > 0 ? first - 1 : 0;
				if (column[i] + 1 > columns) columns = column[i] + 1;
			}
			for (int c = 0; c < columns; c++)
			{
				std::vector<std::pair<double, int>> order;
				for (int i = 0; i < n; i++) if (column[i] == c)
				{
					double sum = 0;
					for (int from : p.reads(i)) sum += row[from];
					order.push_back({p.reads(i).empty() ? 1000 : sum / p.reads(i).size(), i});
				}
				std::stable_sort(order.begin(), order.end(), [](const std::pair<double, int> &a, const std::pair<double, int> &b) { return a.first < b.first; });
				for (size_t k = 0; k < order.size(); k++) row[order[k].second] = (int)k;
				if ((int)order.size() > rows) rows = (int)order.size();
			}
		}
		// a size with room for everything. long ones continue below, like text
		void usualSize(smartSize &w, smartSize &h) const
		{
			const int most = 7, bands = (columns + most - 1) / most;
			w = (columns < most ? columns : most) * 250 + 20;
			h = bands * (rows * 230 + 20) + 40;
		}
		int boxAt(double x, double y) const { for (size_t i = 0; i < boxes.size(); i++) if (boxes[i].has(x, y)) return (int)i; return -1; }

		void draw(Painter &to, Rect r)
		{
			const int n = p.size() + 1;
			std::string knobs;
			for (const auto &k : p.settings().knobs) knobs += (knobs.empty() ? "" : "   ") + k.name + " " + shortNumber(k.value);
			const int foot = knobs.empty() && !p.hasRun() ? 0 : 26;
			// in how many bands are the boxes largest?
			int bands = 1, each = columns;
			double best = 0;
			for (int b = 1; b <= columns; b++)
			{
				const int inEach = (columns + b - 1) / b;
				const double wide = (double)r.w / inEach / 1.15, high = (double)(r.h - foot) / (b * rows), size = wide < high ? wide : high;
				if (size > best * 1.05) { best = size; bands = b; each = inEach; }
			}
			const double wide = (double)r.w / each, high = (double)(r.h - foot) / (bands * rows);
			const int gapX = wide > 160 ? 46 : (int)(wide * 0.28), gapY = high > 120 ? 30 : (int)(high * 0.22);
			boxes.assign(n, Rect{0, 0, 0, 0});
			for (int i = 0; i < n; i++)
			{
				int inColumn = 0;
				for (int k = 0; k < n; k++) inColumn += column[k] == column[i];
				Rect b = {0, 0, (int)wide - gapX, (int)high - gapY};
				if (b.w > 420) b.w = 420;
				if (b.h > b.w + 40) b.h = b.w + 40;
				b.x = (int)(r.x + (column[i] % each + 0.5) * wide - b.w / 2);
				b.y = (int)(r.y + (column[i] / each * rows + (rows - inColumn) * 0.5 + row[i] + 0.5) * high - b.h / 2);
				boxes[i] = b;
			}
			// the arrows, under the boxes
			int lanes = 0;
			for (int i = 0; i < n; i++)
			{
				const std::vector<int> &from = p.reads(i);
				for (size_t k = 0; k < from.size(); k++)
				{
					const Rect a = boxes[from[k]], b = boxes[i];
					const double x0 = a.x + a.w, y0 = a.y + a.h * 0.5, x1 = b.x, y1 = b.y + b.h * (k + 1.0) / (from.size() + 1), half = gapX * 0.5;
					const bool sameBand = column[from[k]] / each == column[i] / each;
					if (sameBand && column[i] == column[from[k]] + 1) curve(to, x0, y0, x1 - 2, y1);
					else // around the boxes in between
					{
						double lane = b.y - gapY * 0.5;
						if (sameBand) // the free height that is closest to a straight arrow
						{
							const double straight = (y0 + y1) / 2;
							std::vector<double> free = {straight};
							const int start = column[from[k]];
							auto between = [&](int other) { return column[other] > start && column[other] < column[i]; };
							for (int m = 0; m < n; m++) if (between(m)) { free.push_back(boxes[m].y - gapY * 0.5); free.push_back(boxes[m].y + boxes[m].h + gapY * 0.5); }
							double least = 1e30;
							for (double y : free)
							{
								bool hits = false;
								for (int m = 0; m < n; m++) hits = hits || (between(m) && y > boxes[m].y - 5 && y < boxes[m].y + boxes[m].h + 5);
								if (!hits && fabs(y - straight) < least) { least = fabs(y - straight); lane = y; }
							}
						}
						lane += (lanes++ % 3 - 1) * 3;
						curve(to, x0, y0, x0 + half, lane);
						piece(to, x0 + half, lane, x1 - half, lane);
						curve(to, x1 - half, lane, x1 - 2, y1);
					}
					piece(to, x1 - 1, y1, x1 - 8, y1 - 5);
					piece(to, x1 - 1, y1, x1 - 8, y1 + 5);
				}
			}
			to.drawStrokes(r);
			for (int i = 0; i < n; i++) box(to, i, boxes[i]);
			if (foot > 0)
			{
				char all[60] = "";
				if (p.hasRun()) snprintf(all, sizeof(all), "all of it: %.3g ms", p.milliseconds());
				const std::string text = std::string(all) + (all[0] != 0 && !knobs.empty() ? "   " : "") + knobs;
				if (textWide(text) < r.w - 20) to.write(r.x + 10, r.y + r.h - 20, text, weakText());
			}
		}
		// one layer, as large as possible
		void drawLayer(Painter &to, int i, Rect r) { box(to, i, r); }
	private:
		static std::string cut(const std::string &s, int wide) { const int letters = wide / letterWide; return (int)s.size() <= letters ? s : letters < 3 ? std::string() : s.substr(0, letters - 2) + ".."; }
		// a layer of another GPU has to be copied to the one that draws
		template <typename U> static smartMemory<U> drawable(smartMemory<U> m)
		{
			if (m.size() == 0 || m.device() == smartCurrentDevice()) return m;
			smartMemory<U> here;
			here = m;
			return here;
		}
		void box(Painter &to, int i, Rect b)
		{
			if (b.w < 6 || b.h < 6) return;
			const bool on = p.isOn(i), input = p.reads(i).empty();
			to.fill(b, input ? make_uchar4(60, 84, 120, 255) : on ? make_uchar4(70, 70, 82, 255) : make_uchar4(42, 42, 50, 255)); // its edge
			Rect in = {b.x + 1, b.y + 1, b.w - 2, b.h - 2};
			to.fill(in, make_uchar4(24, 24, 32, 255));
			std::string name = p.name(i), size, time;
			if (p.versions(i) > 1 && name != p.versionName(i)) name += ": " + std::string(p.versionName(i));
			if (!on) name += " (off)";
			const bool number = p.hasRun() && p.isNumber(i), picture = p.hasRun() && p.isPicture(i);
			smartMemory<float> numbers;
			smartMemory<uchar4> colors;
			if (number) { auto m = drawable(p.numbers(i)); swap(numbers, m); }
			if (picture) { auto m = drawable(p.picture(i)); swap(colors, m); }
			const smartSize shape[4] = {number ? numbers.sizeX() : colors.sizeX(), number ? numbers.sizeY() : colors.sizeY(), number ? numbers.sizeZ() : colors.sizeZ(), number ? numbers.sizeW() : colors.sizeW()};
			if (number || picture)
			{
				int last = 3;
				while (last > 0 && shape[last] <= 1) last--;
				for (int k = 0; k <= last; k++) size += (k > 0 ? " x " : "") + std::to_string(shape[k]);
			}
			if (p.hasRun() && !input && on) { char text[40]; snprintf(text, sizeof(text), "%.3g ms", p.milliseconds(i)); time = text; }
			int y = b.y + 7;
			const int room = b.w - 14;
			for (const std::string *line : {&name, &size, &time})
			{
				if (line->empty() || y + 16 > b.y + b.h) continue;
				to.write(b.x + 8, y, cut(*line, room), line == &name && on ? strongText() : weakText());
				y += 18;
			}
			const Rect r = {b.x + 6, y + 2, b.w - 12, b.y + b.h - 6 - (y + 2)};
			if (p.hasRun() && !number && !picture && r.h > 18) to.write(r.x + 2, r.y, cut("not numbers", r.w), weakText());
			if (r.w < 8 || r.h < 8 || (!number && !picture) || (number ? numbers.size() : colors.size()) == 0) return;
			if (number && numbers.size() == 1) { if (r.h > 18) to.write(r.x + 2, r.y + r.h / 2 - 7, cut(shortNumber(numbers.get(0)), r.w), strongText()); return; }
			if (number && shape[1] == 1 && shape[2] == 1 && shape[3] == 1) // 1D: a line
			{
				const smartStats s = smartMeasure(numbers);
				if (s.count == 0) return;
				const double space = s.high > s.low ? (s.high - s.low) * 0.05 : 1;
				const Plane plane = {r, {0, (double)numbers.size() - 1, false}, {s.low - space, s.high + space, false}, false};
				auto none = smartMemory<float>();
				smartLaunch(inkLines<float>, numbers.size() - 1, none, numbers, to.ink, plane, 1.6f, seriesColor(0));
				to.apply(r);
				return;
			}
			// planes side by side, as large as fits
			smartMemory<float> tiles;
			if (number && shape[2] * shape[3] > 1) { auto flat = smartBorrow(numbers.data(), shape[0], shape[1], shape[2] * shape[3]); auto t = smartTiles(flat); swap(tiles, t); }
			else if (picture && shape[2] * shape[3] > 1) { auto first = colors.slice(0, 1); swap(colors, first); }
			const smartMemory<float> &seen = tiles.size() > 0 ? tiles : numbers;
			const double w = (double)(number ? seen.sizeX() : colors.sizeX()), h = (double)(number ? seen.sizeY() : colors.sizeY());
			const double scale = r.w / w < r.h / h ? r.w / w : r.h / h;
			Rect fit = {0, 0, (int)(w * scale) < 1 ? 1 : (int)(w * scale), (int)(h * scale) < 1 ? 1 : (int)(h * scale)};
			fit.x = r.x + (r.w - fit.w) / 2; fit.y = r.y + (r.h - fit.h) / 2;
			const Plane plane = {fit, {-0.5, w - 0.5, false}, {-0.5, h - 0.5, false}, true};
			if (number) smartLaunch(paintMap<float>, {fit.w, fit.h}, seen, to.picture, MapLook{plane, rangeOf(numbers, NAN, NAN), smartHeat, smartAlongZ, 0, false, false, 0});
			else smartLaunch(paintPicture<uchar4>, {fit.w, fit.h}, colors, to.picture, plane);
		}
	};

	enum LayerKind { pointLayer, lineLayer, bandLayer, barLayer, histogramLayer, levelLayer, mapLayer, sliceLayer, streamLayer, sceneLayer, volumeLayer, landLayer, solidLayer }; // from sceneLayer on: 3D. solid ones can be together
}

////////////////////////////////////////////////////////////////////////////////
// one part of a page: a chart, a map or a 3D view

class smartPanel
{
	typedef smartDetail::Rect Rect;
	typedef smartDetail::Plane Plane;
	typedef smartDetail::Painter Painter;
	typedef smartDetail::Numbers Numbers;
	struct Extent { double x0 = INFINITY, x1 = -INFINITY, y0 = INFINITY, y1 = -INFINITY; };
	struct Layer
	{
		std::string name;
		smartDetail::LayerKind kind;
		bool shown = true, drawn = false;
		int slot = 0; // of its color
		bool painted = false; uchar4 paint = {}; // a color from the user
		float opacity = -1;                      // -1: the usual one
		uchar4 color() const { return painted ? paint : smartDetail::seriesColor(slot); }
		float strength(float usual) const { return opacity < 0 ? usual : opacity; }
		std::function<void(Extent &)> measure;
		std::function<void(Painter &, const Plane &, const Layer &)> draw;
		std::function<bool(double, double, double &)> value; // at a place in a map
		std::vector<std::function<void(const smartDetail::Exchange &)>> follow; // for each array that it shows
		const void *types = NULL;                    // of the arrays, for update()
		std::shared_ptr<std::function<void(void *)>> renew; // the same call again, with a std::tuple of new arrays
		smartDetail::Range range = {0, 1};
		smartColors colors = smartHeat;
		int levels = 0;
		bool valued = false; // points with colors for their values
		smartAxis along = smartAlongZ;
	};
	struct Note { double x, y; std::string text; };
	struct Land // a block of ground. every part has the same shape
	{
		Numbers parts[smartDetail::layerPart];
		std::vector<Numbers> layers;
		smartSize nx, ny;
		float cellX = 1, cellY = 1, tall = 0; // 0: so that it looks good
		smartMemory<float> all;
	};
	std::shared_ptr<Land> land; // the one that water(), below() and the others belong to
	Land &soil(const char *what) { if (!land) smartFail("%s needs a terrain first: page[0].terrain(heights).%s", what, what); return *land; }
	template <typename M> static Numbers partOf(const Land &l, M &&data, const char *what)
	{
		if constexpr (smartDetail::IsVector<typename std::decay<M>::type>::value) // it has no shape
		{
			if ((smartSize)data.size() != l.nx * l.ny) smartFail("%s needs %lld x %lld elements, like the terrain, not %lld", what, l.nx, l.ny, (smartSize)data.size());
		}
		else if (data.sizeX() != l.nx || data.sizeY() != l.ny || data.size() != l.nx * l.ny)
			smartFail("%s needs %lld x %lld elements, like the terrain, not %lld x %lld x %lld", what, l.nx, l.ny, data.sizeX(), data.sizeY(), data.sizeZ() * data.sizeW());
		return Numbers(std::forward<M>(data));
	}
	bool pictured = false; // only finished pictures: no axes
	std::function<int(double, double)> stageAt; // for a pipeline: the stage at a pixel
	int stage = -1;                             // the one that is seen alone
	double units[4] = {NAN, NAN, NAN, NAN};     // what the ends of a map are in the units of the user
	bool mine = false, held = false, over = false; // the left button belongs to the program
	double overX = 0, overY = 0;                   // the mouse, in the data
	double unitX(double v, const Extent &e) const { return units[0] == units[0] ? units[0] + (v - e.x0) / (e.x1 - e.x0) * (units[1] - units[0]) : v; }
	double unitY(double v, const Extent &e) const { return units[2] == units[2] ? units[2] + (v - e.y0) / (e.y1 - e.y0) * (units[3] - units[2]) : v; }

	std::vector<Layer> layers;
	std::vector<Note> notes;
	std::vector<std::string> names; // of bars
	std::string heading, nameX, nameY;
	bool logsX = false, logsY = false, same = false, moved = false, cutting = false;
	double fixed[4] = {NAN, NAN, NAN, NAN}; // x0, x1, y0, y1 from the user
	double view[4] = {0, 1, 0, 1};          // after moving and zooming
	int spanX = 1, spanY = 1, style = -1;
	Rect whole = {0, 0, 0, 0};
	Plane plane = {{0, 0, 0, 0}, {0, 1, false}, {0, 1, false}, false};
	struct Key { Rect r; size_t layer; };
	std::vector<Key> keys;
	smartCamera start; // the camera before the mouse or a key changed it
	bool started = false;
	smartDetail::PageCursor *cursor = NULL;
	smartMemory<uchar4> scene;
	smartMemory<unsigned int> light;
	smartMemory<unsigned long long> nearest;
	smartCamera seen; // follows the camera smoothly
	bool looked = false;
	std::string further; // the view that a click on the title opens
	Rect titlePlace = {0, 0, 0, 0}, usual = {0, 0, 0, 0}; // usual: its place when all panels are seen
	friend class smartPage;

	bool is3D() const { return !layers.empty() && layers[0].kind >= smartDetail::sceneLayer; }
	bool isMap() const { for (const Layer &l : layers) if (l.kind == smartDetail::mapLayer || l.kind == smartDetail::sliceLayer || l.kind == smartDetail::streamLayer) return true; return false; }
	bool hasImage() const { for (const Layer &l : layers) if (l.kind == smartDetail::mapLayer || l.kind == smartDetail::sliceLayer) return true; return false; }
	bool isSlice() const { return !layers.empty() && layers[0].kind == smartDetail::sliceLayer; }
	bool hasBars() const { for (const Layer &l : layers) if (l.kind == smartDetail::barLayer) return true; return false; }

	// a layer with the same name replaces the old one, if that has been drawn. so a loop can give its data again each time
	Layer &add(const char *name, const char *usual, smartDetail::LayerKind kind)
	{
		const bool solid = kind >= smartDetail::sceneLayer;
		if (!layers.empty() && solid != is3D()) smartFail("a panel shows charts and maps, or 3D, but not both. use another panel of the page");
		const std::string called = name != NULL && name[0] != 0 ? name : usual;
		int slot = 0;
		for (Layer &l : layers)
		{
			if (renewed >= 0 ? &l == &layers[renewed] : l.name == called && l.kind == kind && l.drawn) { l.drawn = false; l.measure = nullptr; l.draw = nullptr; l.value = nullptr; l.follow.clear(); newest = (int)(&l - layers.data()); return l; }
			if (l.kind <= smartDetail::histogramLayer && l.slot >= slot) slot = l.slot + 1;
		}
		Layer fresh;
		fresh.name = called; fresh.kind = kind; fresh.slot = slot;
		if (solid) for (Layer &l : layers) if (kind != smartDetail::solidLayer || l.kind != smartDetail::solidLayer) l.shown = false; // only solid ones can be together
		if (solid && layers.empty() && camera.zoom == 1) camera.zoom = kind == smartDetail::landLayer ? 1.6f : kind == smartDetail::volumeLayer || strcmp(usual, "surface") == 0 || strcmp(usual, "flow") == 0 ? 1.4f : 1;
		layers.push_back(fresh);
		newest = (int)layers.size() - 1;
		return layers.back();
	}
	template <typename... A> static void follows(Layer &l, const std::shared_ptr<A> &... arrays)
	{
		(l.follow.push_back([arrays](const smartDetail::Exchange &x) { arrays->follow(x); }), ...);
	}
	// remembers how the newest layer was made, so that update() only needs its arrays
	template <typename... D, typename Call> smartPanel &again(Call call)
	{
		typedef std::tuple<typename std::decay<D>::type...> Arrays;
		Layer &l = layers[newest];
		l.types = &smartDetail::TypeOf<Arrays>::tag;
		const std::string name = l.name;
		l.renew = std::make_shared<std::function<void(void *)>>([call, name](void *p) {
			std::apply([&](auto &... arrays) { call(name.c_str(), std::move(arrays)...); }, *static_cast<Arrays *>(p));
		});
		return *this;
	}
	template <typename D> static typename std::decay<D>::type given(D &&data) // borrowed, or taken over if it is temporary
	{
		if constexpr (!std::is_lvalue_reference<D>::value || smartDetail::IsVector<typename std::decay<D>::type>::value) return std::forward<D>(data);
		else return data.borrow();
	}
	void follow(const smartDetail::Exchange &x)
	{
		for (Layer &l : layers) for (auto &f : l.follow) f(x);
		if (land) { for (const Numbers &n : land->parts) n.follow(x); for (const Numbers &n : land->layers) n.follow(x); }
	}
	int partNamed(const std::string &name) const { return !land ? -1 : name == "water" ? smartDetail::waterPart : name == "groundwater" ? smartDetail::wetPart : name == "paint" ? smartDetail::colorPart : -1; }
	bool has(const std::string &name) const { for (const Layer &l : layers) if (l.name == name) return true; return partNamed(name) >= 0; }
	int newest = -1;  // the layer of the last call
	int renewed = -1; // the layer that update() makes again
	static void sameSize(smartSize a, smartSize b, const char *what) { if (a != b) smartFail("%s: %lld and %lld elements do not fit together", what, a, b); }
	template <typename A, typename B> static void sameShape(const A &a, const B &b, const char *what) // a vector has no shape, only a size
	{
		if constexpr (smartDetail::IsVector<A>::value || smartDetail::IsVector<B>::value) sameSize((smartSize)a.size(), (smartSize)b.size(), what);
		else if (a.sizeX() != b.sizeX() || a.sizeY() != b.sizeY() || a.sizeZ() != b.sizeZ() || a.sizeW() != b.sizeW())
			smartFail("%s: %lld x %lld x %lld and %lld x %lld x %lld elements do not fit together", what, a.sizeX(), a.sizeY(), a.sizeZ() * a.sizeW(), b.sizeX(), b.sizeY(), b.sizeZ() * b.sizeW());
	}

	template <typename M> void addMap(M &&data, const char *name, const char *usual, smartDetail::LayerKind kind, smartAxis along, smartColors colors, float low, float high, int levels, bool smooth)
	{
		auto watched = smartDetail::watch(std::forward<M>(data));
		typedef typename std::remove_const<typename std::remove_pointer<decltype(watched->seen.data())>::type>::type T;
		static_assert(std::is_arithmetic<T>::value, "Smart CUDA: only numbers can be shown");
		const auto &d = watched->seen;
		if (d.size() == 0) smartFail("there is no data to show");
		if (d.sizeW() > 1 || (kind == smartDetail::mapLayer && d.sizeZ() > 1)) smartFail("an image needs 2D data, and a slice 3D data. use slice() to choose a part of this array");
		const bool effect = hasImage() && !(layers[0].drawn && layers[0].name == (name[0] != 0 ? name : usual)); // on top of another map
		Layer &l = add(name, usual, kind);
		follows(l, watched);
		l.colors = colors; l.levels = levels; l.along = along;
		const smartSize nu = along == smartAlongX ? d.sizeY() : d.sizeX(), nv = along == smartAlongZ ? d.sizeY() : d.sizeZ();
		l.measure = [nu, nv](Extent &e) {
			e.x0 = fmin(e.x0, -0.5); e.x1 = fmax(e.x1, nu - 0.5); e.y0 = fmin(e.y0, -0.5); e.y1 = fmax(e.y1, nv - 0.5);
		};
		if (kind == smartDetail::sliceLayer)
		{
			const smartSize shape[3] = {d.sizeX(), d.sizeY(), d.sizeZ()};
			if (memcmp(cursor->shape, shape, sizeof(shape)) != 0)
				for (int a = 0; a < 3; a++) { cursor->shape[a] = shape[a]; cursor->at[a] = shape[a] / 2; }
		}
		smartDetail::PageCursor *at = cursor;
		const smartSize most = (along == smartAlongX ? d.sizeX() : along == smartAlongY ? d.sizeY() : d.sizeZ()) - 1; // another volume of the page may be larger
		auto indexOf = [at, along, kind, most] { return kind != smartDetail::sliceLayer ? 0 : at->at[along] < most ? at->at[along] : most; };
		auto range = std::make_shared<smartDetail::Range>();
		l.draw = [=](Painter &p, const Plane &plane, const Layer &me) {
			const smartMemory<const T> here = watched->here();
			*range = smartDetail::rangeOf(here, low, high);
			smartDetail::MapLook look = {plane, *range, me.colors, along, indexOf(), smooth, effect, me.levels};
			const_cast<Layer &>(me).range = *range;
			smartLaunch(smartDetail::paintMap<T>, {plane.r.w, plane.r.h}, here, p.picture, look);
		};
		l.value = [=](double u, double v, double &found) {
			const smartSize i = (smartSize)floor(u + 0.5), j = (smartSize)floor(v + 0.5), k = indexOf();
			if (i < 0 || j < 0 || i >= nu || j >= nv) return false;
			found = (double)(along == smartAlongX ? watched->seen.get(k, i, j) : along == smartAlongY ? watched->seen.get(i, k, j) : watched->seen.get(i, j, k));
			return true;
		};
	}
	template <typename B> static void fit(B &buffer, smartSize n)
	{
		if (buffer.size() == n && buffer.device() == smartCurrentDevice()) return;
		B fresh(smartDetail::owned, n, 1, 1, 1, NULL, 0, true);
		swap(buffer, fresh);
	}
	template <typename Pts, typename V> void addScene(bool solid, Pts &&points, V values, bool colored, float radius, const char *name)
	{
		auto p = smartDetail::watch(std::forward<Pts>(points));
		if (colored) sameSize(p->seen.size(), values->size(), "points and their values");
		Layer &l = add(name, solid ? "balls" : "points", solid ? smartDetail::solidLayer : smartDetail::sceneLayer);
		follows(l, p, values);
		l.draw = [this, p, values, colored, radius, solid](Painter &painter, const Plane &plane, const Layer &) {
			const Rect r = plane.r;
			const auto here = p->here();
			typedef typename std::decay<decltype(here.data()[0])>::type Point;
			const smartMemory<const float> v = values->here();
			const smartDetail::PointStyle look = {radius, 1, colored ? smartDetail::rangeOf(v, NAN, NAN) : smartDetail::Range{0, 1}, colored};
			const smartDetail::Eye eye = smartDetail::eyeOf(seen, r.w, r.h);
			const smartMemory<float> asFloat(const_cast<float *>(v.data()), v.size(), 1, 1, 1, v.device());
			if (solid) { smartLaunch(smartDetail::addBall<Point>, here.size(), here, asFloat, nearest, r.w, r.h, eye, look); return; }
			fit(scene, (smartSize)r.w * r.h);
			fit(light, (smartSize)r.w * r.h * 3);
			smartDetail::drawPoints(here, asFloat, light, scene, r.w, r.h, eye, look);
			smartLaunch(smartDetail::pastePart<uchar4>, {r.w, r.h}, scene, painter.picture, r);
		};
	}
	smartDetail::SolidLook solidLook(const Plane &plane, const Numbers &values, Layer &l)
	{
		const bool colored = values.size() > 0;
		if (colored) l.range = smartDetail::rangeOf(values.here(), NAN, NAN);
		return {smartDetail::eyeOf(seen, plane.r.w, plane.r.h), plane.r.w, plane.r.h, l.range, colored, make_uchar4(130, 190, 255, 255)};
	}
	template <typename Pts, typename Three> void addMesh(Pts &&points, Three triangles, std::shared_ptr<Numbers> values, const char *name)
	{
		auto p = smartDetail::watch(std::forward<Pts>(points));
		if (values->size() > 0) sameSize(p->seen.size(), values->size(), "points of a mesh and their values");
		auto normals = std::make_shared<smartMemory<float>>();
		Layer &l = add(name, "mesh", smartDetail::solidLayer);
		follows(l, p, triangles, values);
		l.valued = values->size() > 0;
		l.draw = [this, p, triangles, values, normals](Painter &, const Plane &plane, const Layer &me) {
			const auto here = p->here();
			const auto corners = triangles->here();
			typedef typename std::decay<decltype(here.data()[0])>::type Point;
			typedef typename std::decay<decltype(corners.data()[0])>::type Corners;
			static_assert(std::is_same<Corners, int3>::value, "Smart CUDA: the triangles of a mesh are int3, the numbers of 3 points");
			const smartDetail::SolidLook look = solidLook(plane, *values, const_cast<Layer &>(me));
			if (here.size() == 0) return;
			if (corners.size() > 0) // the points may have moved
			{
				fit(*normals, here.size() * 3);
				smartLaunch(smartDetail::toZero<float>, normals->size(), *normals);
				smartLaunch((smartDetail::addNormals<Point, int3, float>), corners.size(), here, corners, *normals);
			}
			else fit(*normals, 1);
			smartLaunch((smartDetail::inkMesh<Point, int3, float>), corners.size() > 0 ? corners.size() : here.size() / 3, here, corners, *normals, values->here(), nearest, look);
		};
	}
	template <typename M> void addSurface(M &&data, float level, std::shared_ptr<Numbers> values, const char *name)
	{
		auto watched = smartDetail::watch(std::forward<M>(data));
		typedef typename std::remove_const<typename std::remove_pointer<decltype(watched->seen.data())>::type>::type T;
		const smartDetail::Field field = {watched->seen.sizeX(), watched->seen.sizeY(), watched->seen.sizeZ()};
		(void)smartDetail::volumeStyle(watched->here(), smartSurface, 0, 0, 1); // checks it
		if (values->size() > 0) sameSize(watched->seen.size(), values->size(), "a surface and its colors");
		Layer &l = add(name, "surface", smartDetail::solidLayer);
		follows(l, watched, values);
		l.valued = values->size() > 0;
		l.draw = [this, watched, field, values, level](Painter &, const Plane &plane, const Layer &me) {
			const smartMemory<const T> here = watched->here();
			const float at = level == level ? level : smartDetail::volumeStyle(here, smartSurface, level, NAN, NAN).level;
			const smartDetail::InkTriangles<float> use = {smartView<unsigned long long, smartWrite>(nearest), smartView<float>(values->here()), field, solidLook(plane, *values, const_cast<Layer &>(me))};
			smartLaunch((smartDetail::march<T, smartDetail::InkTriangles<float>>), {field.nx + 1, field.ny + 1, field.nz + 1}, here, at, use);
		};
	}
	void addFlow(bool arrows, const smartDetail::Field &field, Numbers u, Numbers v, Numbers w, const char *name, int count)
	{
		const bool deep = w.size() > 0;
		sameSize(u.size(), v.size(), "the directions of a flow");
		if (deep) sameSize(u.size(), w.size(), "the directions of a flow");
		if (!deep && field.nz > 1) smartFail("a flow in 3D needs 3 directions: u, v and w");
		if (u.size() == 0 || u.size() != field.nx * field.ny * field.nz) smartFail("a flow needs 2D or 3D data");
		struct State { Numbers u, v, w; smartMemory<float> speed; };
		auto s = std::make_shared<State>();
		s->u = std::move(u); s->v = std::move(v); s->w = std::move(w);
		const bool over = !deep && hasImage(); // white on a map, else with the colors of the speed
		Layer &l = add(name, arrows ? "arrows" : "flow", deep ? smartDetail::solidLayer : smartDetail::streamLayer);
		follows(l, std::shared_ptr<Numbers>(s, &s->u), std::shared_ptr<Numbers>(s, &s->v), std::shared_ptr<Numbers>(s, &s->w));
		l.valued = !over;
		if (!deep) l.measure = [field](Extent &e) { e.x0 = fmin(e.x0, -0.5); e.x1 = fmax(e.x1, field.nx - 0.5); e.y0 = fmin(e.y0, -0.5); e.y1 = fmax(e.y1, field.ny - 0.5); };
		l.draw = [this, s, field, deep, arrows, over, count](Painter &p, const Plane &plane, const Layer &me) {
			const smartMemory<const float> u = s->u.here(), v = s->v.here(), w = s->w.here();
			fit(s->speed, u.size());
			smartLaunch(smartDetail::findSpeed<float>, u.size(), u, v, w, s->speed);
			const smartStats stats = smartMeasure(s->speed);
			const float fastest = stats.count > 0 && stats.high > 0 ? (float)stats.high : 1, time = (float)fmod(p.time * 0.6, 1000);
			const_cast<Layer &>(me).range = {0, fastest};
			if (deep)
			{
				const smartDetail::SolidLook look = {smartDetail::eyeOf(seen, plane.r.w, plane.r.h), plane.r.w, plane.r.h, {0, fastest}, true, {}};
				const smartDetail::SolidFlow flow = {field, fastest, time, arrows, count};
				const float space = field.longest() / count;
				const smartShape shape = arrows ? smartShape{(smartSize)ceilf(field.nx / space), (smartSize)ceilf(field.ny / space), (smartSize)ceilf(field.nz / space)} : smartShape{count};
				smartLaunch(smartDetail::inkSolidFlow<float>, shape, u, v, w, nearest, flow, look);
				return;
			}
			const smartDetail::FlowLook look = {plane, field, fastest, time, arrows, !over, make_uchar4(255, 255, 255, 255)};
			smartLaunch(smartDetail::inkFlow<float>, {plane.r.w / smartDetail::flowSpace + 1, plane.r.h / smartDetail::flowSpace + 1}, u, v, w, p.ink, look);
			p.apply(plane.r, over ? 0.8f : 1);
		};
	}

	// ---- layout

	Extent extent()
	{
		Extent e;
		for (Layer &l : layers) if (l.shown && l.measure) l.measure(e);
		if (!(e.x0 <= e.x1)) { e.x0 = 0; e.x1 = 1; }
		if (!(e.y0 <= e.y1)) { e.y0 = 0; e.y1 = 1; }
		if (!isMap())
		{
			bool based = false, stands = false; // bars stand on 0
			for (const Layer &l : layers) if (l.shown) { based = based || l.kind == smartDetail::barLayer || l.kind == smartDetail::histogramLayer; stands = stands || l.kind == smartDetail::barLayer; }
			const double dx = e.x1 > e.x0 ? e.x1 - e.x0 : e.x1 != 0 ? fabs(e.x1) : 1, dy = e.y1 > e.y0 ? e.y1 - e.y0 : e.y1 != 0 ? fabs(e.y1) : 1;
			if (!stands) { e.x0 -= dx * 0.03; e.x1 += dx * 0.03; }
			if (!(based && !logsY && e.y0 == 0)) e.y0 -= dy * 0.05;
			if (!(based && !logsY && e.y1 == 0)) e.y1 += dy * (stands ? 0.12 : 0.05); // room for the numbers on bars
		}
		if (fixed[0] == fixed[0]) { e.x0 = logsX ? log10(fixed[0]) : fixed[0]; e.x1 = logsX ? log10(fixed[1]) : fixed[1]; }
		if (fixed[2] == fixed[2]) { e.y0 = logsY ? log10(fixed[2]) : fixed[2]; e.y1 = logsY ? log10(fixed[3]) : fixed[3]; }
		return e;
	}

	void draw(Painter &p, Rect r, const smartDetail::PageInput &input)
	{
		using namespace smartDetail;
		whole = r;
		keys.clear();
		p.fill(r, background());
		int top = r.y + 8;
		if (p.seconds > 0 && looked) // the camera of the picture follows the one of the user
		{
			const float t = 1 - expf(-(float)p.seconds * 14);
			float *to = &seen.x;
			const float *from = &camera.x;
			for (int k = 0; k < 7; k++) to[k] += (from[k] - to[k]) * t;
		}
		else seen = camera;
		looked = true;
		titlePlace = {0, 0, 0, 0};
		if (!heading.empty() || !further.empty())
		{
			const std::string text = fitted(heading.empty() ? further : heading, r.w - 20 - (further.empty() ? 0 : 2 * letterWide));
			p.write(r.x + 10, top, text, strongText());
			if (!further.empty()) p.write(r.x + 10 + textWide(text) + letterWide, top, ">", seriesColor(0));
			titlePlace = {r.x, r.y, 10 + textWide(text) + 3 * letterWide, lineHigh + 8};
			top += lineHigh + 4;
		}

		// the names of the layers. a click switches them on and off
		size_t named = 0;
		for (const Layer &l : layers) named += l.kind != levelLayer;
		if (named > 1)
		{
			int x = r.x + 10;
			for (size_t i = 0; i < layers.size(); i++)
			{
				const Layer &l = layers[i];
				if (l.kind == levelLayer) continue;
				const int wide = 18 + textWide(l.name);
				if (x + wide > r.x + r.w - 8 && x > r.x + 10) { x = r.x + 10; top += lineHigh; }
				if (l.kind <= histogramLayer) p.keys.push_back({{x, top + 2, 10, 10}, l.color(), !l.shown ? 0.25f : l.opacity < 0 ? 1.0f : sqrtf(l.opacity)});
				else p.strokes.push_back({x + 1.0f, top + 7.0f, x + 9.0f, top + 7.0f, l.shown ? 6.0f : 1.5f, weakText()});
				p.write(x + 16, top, fitted(l.name, r.x + r.w - 8 - x - 16), l.shown ? strongText() : make_uchar4(100, 100, 108, 255));
				keys.push_back({{x - 4, top - 4, wide + 4, lineHigh}, i});
				x += wide + 16;
			}
			top += lineHigh + 2;
		}
		if (is3D()) draw3D(p, {r.x, top, r.w, r.y + r.h - top});
		else if (pictured) drawPictures(p, {r.x + 4, top - 4, r.w - 8, r.y + r.h - top});
		else if (!layers.empty()) draw2D(p, r, top, input);
		p.draw(p.boxes);
		p.draw(p.keys);
		p.drawStrokes(r);
		p.drawText();
		for (Layer &l : layers) l.drawn = true;
	}
	static std::string fitted(const std::string &s, int wide)
	{
		const int letters = wide / smartDetail::letterWide;
		if ((int)s.size() <= letters) return s;
		return letters < 3 ? std::string() : s.substr(0, letters - 2) + "..";
	}

	static void drawBar(Painter &p, Rect bar, smartDetail::Range range, smartColors colors, int levels, float start = 0) // which color is which value
	{
		smartLaunch(smartDetail::paintBar<uchar4>, {bar.w, bar.h}, p.picture, bar, colors, levels, start);
		const smartDetail::Direction s = {range.low, range.high, false};
		for (const smartDetail::Tick &t : smartDetail::ticksOf(s, bar.h / 50)) p.write(bar.x + 18, (int)(bar.y + (1 - s.at(t.value)) * bar.h) - 7, fitted(t.text, 60), smartDetail::weakText());
	}
	void draw3D(Painter &p, Rect r)
	{
		using namespace smartDetail;
		if (r.w < 8 || r.h < 8) return;
		plane.r = r;
		bool solids = false;
		const Layer *colored = NULL;
		for (const Layer &l : layers) if (l.shown) { solids = solids || l.kind == solidLayer; if (l.valued) colored = &l; }
		if (solids) { fit(nearest, (smartSize)r.w * r.h); smartLaunch(emptyPixels<unsigned long long>, nearest.size(), nearest); }
		for (Layer &l : layers) if (l.shown) l.draw(p, plane, l);
		if (solids) smartLaunch((pasteSolid<uchar4, unsigned long long>), {r.w, r.h}, nearest, p.picture, r);
		if (colored != NULL && r.w > 260 && r.h > 120) drawBar(p, {r.x + r.w - 82, r.y + 24, 12, r.h - 48}, colored->range, smartHeat, 0, 0.25f);
		// where x, y and z are
		const float cy = cosf(camera.yaw), sy = sinf(camera.yaw), cp = cosf(camera.pitch), sp = sinf(camera.pitch), x = r.x + 44.0f, y = r.y + r.h - 44.0f;
		const float right[3] = {cy, 0, -sy}, up[3] = {-sy * sp, cp, -cy * sp};
		for (int a = 0; a < 3 && r.w > 160 && r.h > 160; a++)
		{
			p.strokes.push_back({x, y, x + right[a] * 24, y - up[a] * 24, 2, weakText()});
			p.write((int)(x + right[a] * 34) - 5, (int)(y - up[a] * 34) - 7, std::string(1, (char)('x' + a)), weakText());
		}
	}

	void drawPictures(Painter &p, Rect r)
	{
		if (r.w < 8 || r.h < 8) return;
		const Extent e = extent();
		if (!moved) { view[0] = e.x0; view[1] = e.x1; view[2] = e.y0; view[3] = e.y1; }
		const double ux = (view[1] - view[0]) / r.w, uy = (view[3] - view[2]) / r.h, u = ux > uy ? ux : uy, mx = (view[0] + view[1]) / 2, my = (view[2] + view[3]) / 2;
		plane = {r, {mx - u * r.w / 2, mx + u * r.w / 2, false}, {my - u * r.h / 2, my + u * r.h / 2, false}, true};
		for (Layer &l : layers) if (l.shown) l.draw(p, plane, l);
	}
	void draw2D(Painter &p, Rect r, int top, const smartDetail::PageInput &input)
	{
		using namespace smartDetail;
		const Layer *colored = NULL; // needs a bar with its colors
		for (const Layer &l : layers) if (l.shown && (l.kind == mapLayer || l.kind == sliceLayer || l.valued)) colored = &l;
		std::string sideName = nameY;
		if (!sideName.empty()) { p.write(r.x + 10, top, fitted(sideName, r.w - 20), weakText()); top += lineHigh + 8; }
		else top += 10; // the highest number needs some room

		const Extent e = extent();
		if (!moved) { view[0] = e.x0; view[1] = e.x1; view[2] = e.y0; view[3] = e.y1; }
		const int bottom = r.y + r.h - 28 - (nameX.empty() ? 0 : lineHigh), high = bottom - top;
		Direction sx = {view[0], view[1], logsX}, sy = {view[2], view[3], logsY};
		const bool equal = same || isMap();
		const int after = colored != NULL ? 92 : 16;
		std::vector<Tick> ty;
		int before = 40;
		for (int round = 0; round < 2; round++) // the numbers need room, and the room changes the numbers
		{
			sx = {view[0], view[1], logsX}; sy = {view[2], view[3], logsY};
			plane = {{r.x + before, top, r.w - before - after, high}, sx, sy, isMap() && !isSlice()};
			if (plane.r.w < 20 || plane.r.h < 20) { plane.r.w = plane.r.h = 0; return; }
			if (equal)
			{
				const double ux = (sx.high - sx.low) / plane.r.w, uy = (sy.high - sy.low) / plane.r.h, u = ux > uy ? ux : uy, mx = (sx.low + sx.high) / 2, my = (sy.low + sy.high) / 2;
				sx.low = mx - u * plane.r.w / 2; sx.high = mx + u * plane.r.w / 2;
				sy.low = my - u * plane.r.h / 2; sy.high = my + u * plane.r.h / 2;
				plane.x = sx; plane.y = sy;
			}
			ty = ticksOf(sy, high / 50);
			if (isMap() && units[2] == units[2]) // round numbers in the units of the user
			{
				ty = ticksOf({unitY(sy.low, e), unitY(sy.high, e), false}, high / 50);
				for (Tick &t : ty) t.value = e.y0 + (t.value - units[2]) / (units[3] - units[2]) * (e.y1 - e.y0);
			}
			before = 20;
			for (const Tick &t : ty) if (textWide(t.text) + 20 > before) before = textWide(t.text) + 20;
		}
		const Rect a = plane.r;

		// lines at round numbers, under the data
		const uchar4 grid = make_uchar4(52, 52, 62, 255);
		for (const Tick &t : ty)
		{
			const int y = (int)floor(plane.py(t.value));
			if (y < a.y || y > a.y + a.h || (isMap() && (t.value < e.y0 || t.value > e.y1))) continue;
			if (!isMap()) p.under.push_back({{a.x, y, a.w, 1}, grid, 1});
			p.write(a.x - 8 - textWide(t.text), y - 7, t.text, weakText());
		}
		if (hasBars() && !names.empty()) writeNames(p, a);
		else
		{
			std::vector<Tick> tx = ticksOf(sx, a.w / 90);
			if (isMap() && units[0] == units[0])
			{
				tx = ticksOf({unitX(sx.low, e), unitX(sx.high, e), false}, a.w / 90);
				for (Tick &t : tx) t.value = e.x0 + (t.value - units[0]) / (units[1] - units[0]) * (e.x1 - e.x0);
			}
			int free = a.x - 30;
			for (const Tick &t : tx)
			{
				const int x = (int)floor(plane.px(t.value)), from = x - textWide(t.text) / 2 + 1;
				if (x < a.x || x > a.x + a.w || (isMap() && (t.value < e.x0 || t.value > e.x1))) continue;
				if (!isMap()) p.under.push_back({{x, a.y, 1, a.h}, grid, 1});
				if (from < free || from + textWide(t.text) > r.x + r.w) continue;
				p.write(from, a.y + a.h + 8, t.text, weakText());
				free = from + textWide(t.text) + letterWide;
			}
		}
		if (!nameX.empty()) p.write(a.x + (a.w - textWide(fitted(nameX, a.w))) / 2, a.y + a.h + 8 + lineHigh, fitted(nameX, a.w), weakText());
		p.draw(p.under);

		for (Layer &l : layers) if (l.shown) l.draw(p, plane, l);

		if (colored != NULL)
		{
			drawBar(p, {a.x + a.w + 14, a.y, 12, a.h}, colored->range, colored->colors, colored->levels, colored->valued ? 0.25f : 0);
		}
		if (isSlice()) // the point that the other slices go through
		{
			const smartAxis along = layers[0].along;
			const double x = plane.px((double)cursor->at[along == smartAlongX ? 1 : 0]), y = plane.py((double)cursor->at[along == smartAlongZ ? 1 : 2]);
			if (x >= a.x && x < a.x + a.w) p.boxes.push_back({{(int)x, a.y, 1, a.h}, seriesColor(3), 0.6f});
			if (y >= a.y && y < a.y + a.h) p.boxes.push_back({{a.x, (int)y, a.w, 1}, seriesColor(3), 0.6f});
		}
		for (const Note &n : notes)
		{
			const double x = plane.px(n.x), y = plane.py(n.y);
			if (a.has(x, y)) boxed(p, a, (int)x + 10, (int)y - 10, n.text);
		}
		if (a.has(input.x, input.y)) // what is under the mouse
		{
			const double tx = (input.x - a.x) / a.w, tyy = (input.y - a.y) / a.h, vx = plane.x.back(tx), vy = plane.y.back(plane.down ? tyy : 1 - tyy);
			std::string text;
			if (isMap())
			{
				double v;
				for (const Layer &l : layers) if (l.shown && l.value && l.value(vx, vy, v)) { char found[40]; snprintf(found, sizeof(found), "%.5g", v); text += (text.empty() ? "" : ", ") + std::string(found); }
				if (!text.empty()) { char where[60]; if (units[0] == units[0]) snprintf(where, sizeof(where), "(%.4g, %.4g): ", unitX(vx, e), unitY(vy, e)); else snprintf(where, sizeof(where), "(%d, %d): ", (int)floor(vx + 0.5), (int)floor(vy + 0.5)); text = where + text; }
			}
			else if (!hasBars()) { char where[60]; snprintf(where, sizeof(where), "%.5g, %.5g", vx, vy); text = where; }
			if (!text.empty()) boxed(p, a, (int)input.x + 14, (int)input.y - 26, text);
		}
	}
	// text on a dark box, inside of the chart
	static void boxed(Painter &p, Rect a, int x, int y, const std::string &all)
	{
		using namespace smartDetail;
		const std::string text = fitted(all, a.w - 12);
		const int wide = textWide(text) + 6;
		if (x + wide > a.x + a.w) x = a.x + a.w - wide;
		if (x < a.x + 6) x = a.x + 6;
		if (y < a.y + 6) y = a.y + 6;
		if (y + lineHigh > a.y + a.h) y = a.y + a.h - lineHigh;
		p.boxes.push_back({{x - 5, y - 4, wide + 4, lineHigh + 2}, make_uchar4(0, 0, 0, 255), 0.75f});
		p.write(x, y, text, strongText());
	}
	void writeNames(Painter &p, Rect a)
	{
		using namespace smartDetail;
		int widest = 0;
		for (const std::string &n : names) if (textWide(n) > widest) widest = textWide(n);
		const double slot = plane.px(1) - plane.px(0);
		const int most = slot * 2 < 5 * letterWide ? 5 * letterWide : (int)(slot * 2), room = widest < most ? widest : most;
		int step = 1;
		while (slot > 0 && slot * step < (room < slot * 1.0 ? room : (int)slot) + 1 && step < (int)names.size()) step++;
		if (slot * step < 3 * letterWide) step = (int)ceil(3 * letterWide / slot);
		for (size_t i = 0; i < names.size(); i += step)
		{
			const std::string text = fitted(names[i], (int)(slot * step) - 4);
			const int x = (int)plane.px((double)i) - textWide(text) / 2;
			if (x >= a.x - 20 && x + textWide(text) <= a.x + a.w + 12) p.write(x, a.y + a.h + 8, text, weakText());
		}
	}

	// ---- the mouse and the keys

	void zoomAt(double x, double y, double factor)
	{
		const Rect a = plane.r;
		if (a.w <= 0) return;
		const double tx = (x - a.x) / a.w, t = (y - a.y) / a.h, ty = plane.down ? t : 1 - t;
		const double mx = plane.x.low + tx * (plane.x.high - plane.x.low), my = plane.y.low + ty * (plane.y.high - plane.y.low);
		const double wide = (plane.x.high - plane.x.low) * factor, high = (plane.y.high - plane.y.low) * factor;
		if (wide < (fabs(mx) + 1e-30) * 1e-6 || high < (fabs(my) + 1e-30) * 1e-6 || wide > 1e30 || high > 1e30) return; // a float has no more digits
		view[0] = mx - tx * wide; view[1] = view[0] + wide;
		view[2] = my - ty * high; view[3] = view[2] + high;
		moved = true;
	}
	void moveBy(double dx, double dy)
	{
		if (plane.r.w <= 0) return;
		const double x = -dx / plane.r.w * (plane.x.high - plane.x.low), y = (plane.down ? -dy : dy) / plane.r.h * (plane.y.high - plane.y.low);
		view[0] = plane.x.low + x; view[1] = plane.x.high + x;
		view[2] = plane.y.low + y; view[3] = plane.y.high + y;
		plane.x.low = view[0]; plane.x.high = view[1]; plane.y.low = view[2]; plane.y.high = view[3];
		moved = true;
	}
	void shiftCamera(float right, float up, float forward)
	{
		const smartDetail::Eye e = smartDetail::eyeOf(camera, 100, 100);
		const smartDetail::Vector v = e.right * right + e.up * up + e.forward * forward;
		camera.x += v.x; camera.y += v.y; camera.z += v.z;
	}
	void turnCamera(double dx, double dy, bool around)
	{
		const smartDetail::Eye before = smartDetail::eyeOf(camera, 100, 100);
		const float speed = (around ? -1.5f : 4.0f) / (plane.r.h > 0 ? plane.r.h : 1);
		camera.yaw -= (float)dx * speed;
		camera.pitch += (float)dy * speed;
		if (camera.pitch > 1.55f) camera.pitch = 1.55f;
		if (camera.pitch < -1.55f) camera.pitch = -1.55f;
		if (!around) return;
		const smartDetail::Eye now = smartDetail::eyeOf(camera, 100, 100); // look around: the eye stays where it is
		camera.x += before.position.x - now.position.x; camera.y += before.position.y - now.position.y; camera.z += before.position.z - now.position.z;
	}
	void click(double x, double y)
	{
		for (const Key &k : keys) if (k.r.has(x, y)) return switchLayer(k.layer);
	}
	void switchLayer(size_t i)
	{
		if (i >= layers.size()) return;
		const bool solid = layers[i].kind == smartDetail::solidLayer;
		if (is3D() && (!solid || !layers[i].shown)) // only solid ones can be together
			for (size_t k = 0; k < layers.size(); k++) layers[k].shown = k == i || (solid && layers[k].kind == smartDetail::solidLayer && layers[k].shown);
		else if (!is3D() || solid) layers[i].shown = !layers[i].shown;
	}
	void choosePoint(double x, double y)
	{
		const Rect a = plane.r;
		const double t = (y - a.y) / a.h, u = plane.x.back((x - a.x) / a.w), v = plane.y.back(plane.down ? t : 1 - t);
		const smartAxis along = layers[0].along;
		setCursor(along == smartAlongX ? 1 : 0, (smartSize)floor(u + 0.5));
		setCursor(along == smartAlongZ ? 1 : 2, (smartSize)floor(v + 0.5));
	}
	void setCursor(int a, smartSize i) { cursor->at[a] = i < 0 ? 0 : i >= cursor->shape[a] ? cursor->shape[a] - 1 : i; }

	// true if the picture jumps, so that the page can fade
	bool react(const smartDetail::PageInput &in, double dx, double dy, bool began)
	{
		const std::string before = switches();
		over = plane.r.has(in.x, in.y) && !is3D();
		held = over && in.left && (held || began);
		if (over)
		{
			const double t = (in.y - plane.r.y) / plane.r.h;
			overX = plane.x.back((in.x - plane.r.x) / plane.r.w); overY = plane.y.back(plane.down ? t : 1 - t);
		}
		if (stageAt)
		{
			if (began && stage >= 0) stage = -1;
			else if (began) stage = stageAt(in.x, in.y);
			if (in.does[smartReset]) stage = -1;
			return switches() != before;
		}
		if (!started) { start = camera; started = true; }
		if (began) click(in.x, in.y);
		const bool *does = in.does;
		if (isSlice() && does[smartNextSlice] != does[smartLastSlice]) setCursor(layers[0].along, cursor->at[layers[0].along] + (does[smartNextSlice] ? 1 : -1));
		for (int k = 0; k < 9; k++) if (does[smartLayer1 + k]) switchLayer(k);
		const bool wasMoved = moved;
		if (does[smartReset]) reset();
		if (is3D())
		{
			if (does[smartLookX]) { camera.yaw = nearestTurn(1.5708f, camera.yaw); camera.pitch = 0; }
			if (does[smartLookY]) { camera.yaw = nearestTurn(0, camera.yaw); camera.pitch = 1.55f; }
			if (does[smartLookZ]) { camera.yaw = nearestTurn(0, camera.yaw); camera.pitch = 0; }
			if (does[smartNextStyle]) style = style < 0 ? -2 : (style + 1) % 3; // -2: the one after its own
			if (does[smartCut]) cutting = !cutting;
		}
		const bool inside = plane.r.has(in.x - dx, in.y - dy);
		if (is3D())
		{
			if (inside && in.left && !began) turnCamera(dx, dy, does[smartLookAround]);
			const float unit = 4 * camera.radius / camera.zoom;
			if (inside && in.right) shiftCamera((float)(-dx * unit / plane.r.h), (float)(dy * unit / plane.r.h), 0);
			camera.zoom *= (float)pow(1.1, in.scroll);
			camera.zoom = camera.zoom < 0.1f ? 0.1f : camera.zoom > 50 ? 50 : camera.zoom;
			const float step = (float)in.seconds * camera.radius * 0.8f;
			shiftCamera(step * (does[smartFlyRight] - does[smartFlyLeft]), step * (does[smartFlyUp] - does[smartFlyDown]), step * (does[smartFlyForward] - does[smartFlyBack]));
			return switches() != before;
		}
		const bool jumps = switches() != before || (wasMoved && in.does[smartReset]);
		if (in.scroll != 0 && plane.r.has(in.x, in.y)) zoomAt(in.x, in.y, pow(0.85, in.scroll));
		if (!inside) return jumps;
		if (isSlice() && in.left) choosePoint(in.x, in.y);
		else if ((in.left && !began && !mine) || in.right) moveBy(dx, dy);
		return jumps;
	}
	std::string switches() const { std::string s = std::to_string(style) + (cutting ? "c" : "") + std::to_string(stage); for (const Layer &l : layers) s += l.shown ? '1' : '0'; return s; }
	static float nearestTurn(float to, float now) { return to + 6.2831853f * roundf((now - to) / 6.2831853f); } // not around several times

public:
	smartCamera camera; // for 3D

	smartPanel() {}
	smartPanel(const smartPanel &) = delete;
	smartPanel &operator=(const smartPanel &) = delete;

	// ---- charts. x and y are smartMemory in any place, or std::vector

	// a dot for each pair. many dots: how many are on each pixel
	template <typename X, typename Y, typename = smartDetail::NeedsData<X>, typename = smartDetail::NeedsData<Y>>
	smartPanel &scatter(X &&x, Y &&y, const char *name = "") 
	{
		addPoints(Numbers(std::forward<X>(x)), Numbers(std::forward<Y>(y)), Numbers(), name);
		return again<X, Y>([this](const char *n, auto &&a, auto &&b) { this->scatter(std::move(a), std::move(b), n); });
	}
	// the color shows a third number
	template <typename X, typename Y, typename V, typename = smartDetail::NeedsData<X>, typename = smartDetail::NeedsData<Y>, typename = smartDetail::NeedsData<V>>
	smartPanel &scatter(X &&x, Y &&y, V &&values, const char *name = "")
	{
		addPoints(Numbers(std::forward<X>(x)), Numbers(std::forward<Y>(y)), Numbers(std::forward<V>(values)), name);
		return again<X, Y, V>([this](const char *n, auto &&a, auto &&b, auto &&c) { this->scatter(std::move(a), std::move(b), std::move(c), n); });
	}
	// from one element to the next. NaN is a gap
	template <typename Y, typename = smartDetail::NeedsData<Y>>
	smartPanel &line(Y &&y, const char *name = "") 
	{
		addLine(Numbers(), Numbers(std::forward<Y>(y)), name);
		return again<Y>([this](const char *n, auto &&a) { this->line(std::move(a), n); });
	}
	template <typename X, typename Y, typename = smartDetail::NeedsData<X>, typename = smartDetail::NeedsData<Y>>
	smartPanel &line(X &&x, Y &&y, const char *name = "")
	{
		Numbers a(std::forward<X>(x)), b(std::forward<Y>(y));
		sameSize(a.size(), b.size(), "x and y of a line");
		addLine(std::move(a), std::move(b), name);
		return again<X, Y>([this](const char *n, auto &&c, auto &&d) { this->line(std::move(c), std::move(d), n); });
	}
	// a line, and the area between it and 0 shaded. x must grow. for a part of it, give slices
	template <typename Y, typename = smartDetail::NeedsData<Y>>
	smartPanel &area(Y &&y, const char *name = "")
	{
		addArea(Numbers(), Numbers(std::forward<Y>(y)), name);
		return again<Y>([this](const char *n, auto &&a) { this->area(std::move(a), n); });
	}
	template <typename X, typename Y, typename = smartDetail::NeedsData<X>, typename = smartDetail::NeedsData<Y>>
	smartPanel &area(X &&x, Y &&y, const char *name = "")
	{
		Numbers a(std::forward<X>(x)), b(std::forward<Y>(y));
		sameSize(a.size(), b.size(), "x and y of an area");
		addArea(std::move(a), std::move(b), name);
		return again<X, Y>([this](const char *n, auto &&c, auto &&d) { this->area(std::move(c), std::move(d), n); });
	}
	// the area between two lines, for what is uncertain. x must grow
	template <typename X, typename L, typename H, typename = smartDetail::NeedsData<X>, typename = smartDetail::NeedsData<L>, typename = smartDetail::NeedsData<H>>
	smartPanel &band(X &&x, L &&low, H &&high, const char *name = "")
	{
		auto a = std::make_shared<Numbers>(std::forward<X>(x)), b = std::make_shared<Numbers>(std::forward<L>(low)), c = std::make_shared<Numbers>(std::forward<H>(high));
		sameSize(a->size(), b->size(), "x and the lower line of a band");
		sameSize(a->size(), c->size(), "x and the upper line of a band");
		Layer &l = add(name, "band", smartDetail::bandLayer);
		follows(l, a, b, c);
		l.measure = [this, a, b, c](Extent &e) { a->range(logsX, e.x0, e.x1); b->range(logsY, e.y0, e.y1); c->range(logsY, e.y0, e.y1); };
		l.draw = [a, b, c](Painter &p, const Plane &plane, const Layer &me) {
			smartLaunch(smartDetail::inkBand<float>, c->size(), a->here(), b->here(), c->here(), p.ink, plane, me.color());
			p.apply(plane.r, me.strength(0.3f));
		};
		return again<X, L, H>([this](const char *n, auto &&d, auto &&f, auto &&g) { this->band(std::move(d), std::move(f), std::move(g), n); });
	}
	// one bar for each element, with names under them. a second call puts its bars next to the first
	template <typename V, typename = smartDetail::NeedsData<V>>
	smartPanel &bars(V &&values, const std::vector<std::string> &under = {}, const char *name = "")
	{
		auto v = std::make_shared<Numbers>(std::forward<V>(values));
		if (!under.empty()) { sameSize(v->size(), (smartSize)under.size(), "bars and their names"); names = under; }
		Layer &l = add(name, "bars", smartDetail::barLayer);
		follows(l, v);
		l.measure = [this, v](Extent &e) {
			v->range(logsY, e.y0, e.y1);
			if (!logsY) { e.y0 = fmin(e.y0, 0); e.y1 = fmax(e.y1, 0); }
			e.x0 = fmin(e.x0, -0.6); e.x1 = fmax(e.x1, v->size() - 0.4);
		};
		l.draw = [this, v](Painter &p, const Plane &plane, const Layer &me) {
			int count = 0, mine = 0;
			for (const Layer &other : layers) if (other.kind == smartDetail::barLayer && other.shown) { if (&other == &me) mine = count; count++; }
			const double slot = plane.px(1) - plane.px(0);
			float wide = (float)(slot * 0.8 / count);
			if (wide > 48) wide = 48;
			const float gap = wide > 6 ? 2 : 0;
			smartDetail::BarLook look = {plane, 0, 1, (mine - count * 0.5f) * wide + gap / 2, wide - gap, false, me.color()};
			smartLaunch(smartDetail::inkBars<float>, v->size(), v->here(), p.ink, look);
			p.apply(plane.r, me.strength(1));
			if (count > 1 || v->size() > 40) return;
			const std::vector<float> numbers = v->here().toVector(); // few enough to write them down
			for (size_t i = 0; i < numbers.size(); i++)
			{
				const std::string text = smartDetail::shortNumber(numbers[i]);
				const double x = plane.px((double)i), y = plane.py(numbers[i]);
				if (smartDetail::textWide(text) < slot && plane.r.has(x, y - 18) && numbers[i] == numbers[i]) p.write((int)x - smartDetail::textWide(text) / 2, (int)y - (numbers[i] < 0 ? -4 : 18), text, smartDetail::strongText());
			}
		};
		return again<V>([this, under](const char *n, auto &&a) { this->bars(std::move(a), under, n); });
	}
	// how often the values occur, in at most 256 equal steps from low to high. without them: from the smallest to the largest
	template <typename V, typename = smartDetail::NeedsData<V>>
	smartPanel &histogram(V &&values, int steps = 50, const char *name = "", float low = NAN, float high = NAN)
	{
		if (steps < 1 || steps > smartDetail::binsAtMost) smartFail("a histogram has 1 to %d steps, not %d", smartDetail::binsAtMost, steps);
		struct State { Numbers data; smartMemory<unsigned int> counts; smartMemory<float> heights; double low = 0, step = 1; };
		auto s = std::make_shared<State>();
		s->data = Numbers(std::forward<V>(values));
		Layer &l = add(name, "values", smartDetail::histogramLayer);
		follows(l, std::shared_ptr<Numbers>(s, &s->data));
		l.measure = [this, s, steps, low, high](Extent &e) {
			double a = INFINITY, b = -INFINITY, y0 = INFINITY, y1 = -INFINITY;
			s->data.range(false, a, b);
			if (low == low) a = low;
			if (high == high) b = high;
			if (!(a <= b)) return;
			if (a == b) { a -= 0.5; b += 0.5; }
			s->low = a; s->step = (b - a) / steps;
			if (s->counts.size() != steps || s->counts.device() != smartCurrentDevice())
			{
				auto c = smartOwn<unsigned int>(steps); auto h = smartOwn<float>(steps);
				swap(s->counts, c); swap(s->heights, h);
			}
			s->counts = std::vector<unsigned int>(steps, 0);
			const smartMemory<const float> here = s->data.here();
			smartLaunchBlocks(smartDetail::countValues<float>, (here.size() + smartDetail::elementsPerThread - 1) / smartDetail::elementsPerThread, smartDetail::binsAtMost, here, s->counts, a, steps / (b - a));
			smartLaunch((smartDetail::toNumbers<float, unsigned int>), steps, s->counts, s->heights);
			Numbers(s->heights).range(logsY, y0, y1);
			e.x0 = fmin(e.x0, logsX ? (a > 0 ? log10(a) : e.x0) : a); e.x1 = fmax(e.x1, logsX ? (b > 0 ? log10(b) : e.x1) : b);
			e.y0 = fmin(e.y0, logsY ? y0 : 0); e.y1 = fmax(e.y1, y1);
		};
		l.draw = [s](Painter &p, const Plane &plane, const Layer &me) {
			if (s->heights.size() == 0) return;
			smartDetail::BarLook look = {plane, s->low, s->step, 0, 0, true, me.color()};
			smartLaunch(smartDetail::inkBars<float>, s->heights.size(), s->heights, p.ink, look);
			p.apply(plane.r, me.strength(0.85f));
		};
		return again<V>([this, steps, low, high](const char *n, auto &&a) { this->histogram(std::move(a), steps, n, low, high); });
	}
	// a dashed line across the chart, for a limit or a target
	smartPanel &level(double y, const char *name = "")
	{
		Layer &l = add(name, "level", smartDetail::levelLayer);
		const std::string text = std::string(name) + (name[0] != 0 ? ": " : "") + smartDetail::shortNumber(y);
		l.measure = [this, y](Extent &e) { const double v = logsY ? log10(y) : y; if (v == v) { e.y0 = fmin(e.y0, v); e.y1 = fmax(e.y1, v); } };
		l.draw = [y, text](Painter &p, const Plane &plane, const Layer &) {
			const double at = plane.py(y);
			const Rect &a = plane.r;
			if (!(at >= a.y && at < a.y + a.h)) return;
			for (int x = a.x; x < a.x + a.w; x += 10) p.boxes.push_back({{x, (int)at, x + 6 > a.x + a.w ? a.x + a.w - x : 6, 2}, smartDetail::weakText(), 1});
			p.write(a.x + a.w - smartDetail::textWide(text) - 6, (int)at - 20 < a.y ? (int)at + 6 : (int)at - 20, text, smartDetail::weakText());
		};
		return *this;
	}

	// ---- maps

	// 2D data as colors, with row 0 at the top. a second one covers the first where its values are high
	template <typename M, typename = smartDetail::NeedsData<M>>
	smartPanel &image(M &&data, const char *name = "", smartColors colors = smartHeat, float low = NAN, float high = NAN)
	{
		addMap(std::forward<M>(data), name, "image", smartDetail::mapLayer, smartAlongZ, colors, low, high, 0, false);
		return again<M>([this, colors, low, high](const char *n, auto &&a) { this->image(std::move(a), n, colors, low, high); });
	}
	// the same with a line between the levels
	template <typename M, typename = smartDetail::NeedsData<M>>
	smartPanel &contours(M &&data, int levels = 10, const char *name = "", smartColors colors = smartHeat, float low = NAN, float high = NAN)
	{
		smartDetail::checkLevels(levels);
		addMap(std::forward<M>(data), name, "contours", smartDetail::mapLayer, smartAlongZ, colors, low, high, levels, true);
		return again<M>([this, levels, colors, low, high](const char *n, auto &&a) { this->contours(std::move(a), levels, n, colors, low, high); });
	}
	// a slice of 3D data. all slices of a page go through the same point, which the mouse moves
	template <typename M, typename = smartDetail::NeedsData<M>>
	smartPanel &slice(M &&volume, smartAxis along = smartAlongZ, const char *name = "", smartColors colors = smartGray, float low = NAN, float high = NAN)
	{
		addMap(std::forward<M>(volume), name, "slice", smartDetail::sliceLayer, along, colors, low, high, 0, true);
		static const char *across[3] = {"y", "x", "x"}, *upwards[3] = {"z", "z", "y"};
		if (nameX.empty() && nameY.empty()) axes(across[along], upwards[along]);
		return again<M>([this, along, colors, low, high](const char *n, auto &&a) { this->slice(std::move(a), along, n, colors, low, high); });
	}

	// ---- 3D. of several, one is shown at a time. but balls, meshes, surfaces and flows can be in one scene

	template <typename M, typename = smartDetail::NeedsData<M>>
	smartPanel &volume(M &&data, smartVolumeStyle how = smartGlow, float level = NAN, const char *name = "", float low = NAN, float high = NAN)
	{
		auto watched = smartDetail::watch(std::forward<M>(data));
		typedef typename std::remove_const<typename std::remove_pointer<decltype(watched->seen.data())>::type>::type T;
		(void)smartDetail::volumeStyle(watched->here(), how, 0, 0, 1); // checks it
		Layer &l = add(name, "volume", smartDetail::volumeLayer);
		follows(l, watched);
		l.draw = [this, watched, how, level, low, high](Painter &p, const Plane &plane, const Layer &) {
			const smartMemory<const T> here = watched->here();
			if (style == -2) style = (how + 1) % 3;
			const smartDetail::VolumeStyle look = smartDetail::volumeStyle(here, style >= 0 ? (smartVolumeStyle)style : how, level, low, high);
			const smartSize shape[3] = {here.sizeX(), here.sizeY(), here.sizeZ()};
			const bool linked = memcmp(shape, cursor->shape, sizeof(shape)) == 0; // the corner is at the point of the slices
			const smartDetail::Vector corner = linked ? smartDetail::Vector{cursor->at[0] + 0.5f, cursor->at[1] + 0.5f, cursor->at[2] + 0.5f}
				: smartDetail::Vector{shape[0] * 0.5f, shape[1] * 0.5f, shape[2] * 0.5f};
			smartLaunch(smartDetail::paintVolume<T>, {plane.r.w, plane.r.h}, here, p.picture, plane.r, smartDetail::eyeOf(seen, plane.r.w, plane.r.h), look, cutting, corner);
		};
		return again<M>([this, how, level, low, high](const char *n, auto &&a) { this->volume(std::move(a), how, level, n, low, high); });
	}
	// float3 or float4, in a scene from -1 to 1. for others, set camera.radius
	template <typename Pts, typename = smartDetail::NeedsData<Pts>>
	smartPanel &points(Pts &&p, float radius = 0.01f, const char *name = "") { addScene(false, std::forward<Pts>(p), std::make_shared<Numbers>(), false, radius, name); return again<Pts>([this, radius](const char *n, auto &&a) { this->points(std::move(a), radius, n); }); }
	template <typename Pts, typename V, typename = smartDetail::NeedsData<Pts>, typename = smartDetail::NeedsData<V>>
	smartPanel &points(Pts &&p, V &&values, float radius = 0.01f, const char *name = "") { addScene(false, std::forward<Pts>(p), std::make_shared<Numbers>(std::forward<V>(values)), true, radius, name); return again<Pts, V>([this, radius](const char *n, auto &&a, auto &&b) { this->points(std::move(a), std::move(b), radius, n); }); }
	template <typename Pts, typename = smartDetail::NeedsData<Pts>>
	smartPanel &balls(Pts &&p, float radius = 0.02f, const char *name = "") { addScene(true, std::forward<Pts>(p), std::make_shared<Numbers>(), false, radius, name); return again<Pts>([this, radius](const char *n, auto &&a) { this->balls(std::move(a), radius, n); }); }
	template <typename Pts, typename V, typename = smartDetail::NeedsData<Pts>, typename = smartDetail::NeedsData<V>>
	smartPanel &balls(Pts &&p, V &&values, float radius = 0.02f, const char *name = "") { addScene(true, std::forward<Pts>(p), std::make_shared<Numbers>(std::forward<V>(values)), true, radius, name); return again<Pts, V>([this, radius](const char *n, auto &&a, auto &&b) { this->balls(std::move(a), std::move(b), radius, n); }); }

	// triangles: three float3 or float4 after each other for each one, or points and an int3 with the numbers of three points
	template <typename Pts, typename = smartDetail::NeedsData<Pts>>
	smartPanel &mesh(Pts &&p, const char *name = "") { addMesh(std::forward<Pts>(p), smartDetail::watch(std::vector<int3>()), std::make_shared<Numbers>(), name); return again<Pts>([this](const char *n, auto &&a) { this->mesh(std::move(a), n); }); }
	template <typename Pts, typename Three, typename = smartDetail::NeedsData<Pts>, typename = smartDetail::NeedsData<Three>>
	smartPanel &mesh(Pts &&p, Three &&triangles, const char *name = "") { addMesh(std::forward<Pts>(p), smartDetail::watch(std::forward<Three>(triangles)), std::make_shared<Numbers>(), name); return again<Pts, Three>([this](const char *n, auto &&a, auto &&b) { this->mesh(std::move(a), std::move(b), n); }); }
	template <typename Pts, typename Three, typename V, typename = smartDetail::NeedsData<Pts>, typename = smartDetail::NeedsData<Three>, typename = smartDetail::NeedsData<V>>
	smartPanel &mesh(Pts &&p, Three &&triangles, V &&values, const char *name = "")
	{
		addMesh(std::forward<Pts>(p), smartDetail::watch(std::forward<Three>(triangles)), std::make_shared<Numbers>(std::forward<V>(values)), name);
		return again<Pts, Three, V>([this](const char *n, auto &&a, auto &&b, auto &&c) { this->mesh(std::move(a), std::move(b), std::move(c), n); });
	}
	// where 3D data crosses a level, as triangles that are made again for each picture. with other 3D data as its colors
	template <typename M, typename = smartDetail::NeedsData<M>>
	smartPanel &surface(M &&data, float level = NAN, const char *name = "") { addSurface(std::forward<M>(data), level, std::make_shared<Numbers>(), name); return again<M>([this, level](const char *n, auto &&a) { this->surface(std::move(a), level, n); }); }
	template <typename M, typename V, typename = smartDetail::NeedsData<M>, typename = smartDetail::NeedsData<V>>
	smartPanel &surface(M &&data, float level, V &&colors, const char *name = "") { sameShape(data, colors, "a surface and its colors"); addSurface(std::forward<M>(data), level, std::make_shared<Numbers>(std::forward<V>(colors)), name); return again<M, V>([this, level](const char *n, auto &&a, auto &&b) { this->surface(std::move(a), level, std::move(b), n); }); }

	// ---- flows. u, v (and w) are how fast it goes in x, y (and z). 2D also on top of an image, 3D together with surface(), mesh() and balls()

	// lines that follow the flow. they run in a window
	template <typename U, typename V, typename = smartDetail::NeedsData<U>, typename = smartDetail::NeedsData<V>>
	smartPanel &streamlines(U &&u, V &&v, const char *name = "")
	{
		sameShape(u, v, "the directions of a flow");
		const smartDetail::Field field = {u.sizeX(), u.sizeY(), u.sizeZ()};
		addFlow(false, field, Numbers(std::forward<U>(u)), Numbers(std::forward<V>(v)), Numbers(), name, 0);
		return again<U, V>([this](const char *n, auto &&a, auto &&b) { this->streamlines(std::move(a), std::move(b), n); });
	}
	template <typename U, typename V, typename W, typename = smartDetail::NeedsData<U>, typename = smartDetail::NeedsData<V>, typename = smartDetail::NeedsData<W>>
	smartPanel &streamlines(U &&u, V &&v, W &&w, const char *name = "", int lines = 500)
	{
		if (lines < 1) smartFail("a flow needs at least one line");
		sameShape(u, v, "the directions of a flow");
		sameShape(u, w, "the directions of a flow");
		const smartDetail::Field field = {u.sizeX(), u.sizeY(), u.sizeZ()};
		addFlow(false, field, Numbers(std::forward<U>(u)), Numbers(std::forward<V>(v)), Numbers(std::forward<W>(w)), name, lines);
		return again<U, V, W>([this, lines](const char *n, auto &&a, auto &&b, auto &&c) { this->streamlines(std::move(a), std::move(b), std::move(c), n, lines); });
	}
	// an arrow at regular places, longer where it is faster
	template <typename U, typename V, typename = smartDetail::NeedsData<U>, typename = smartDetail::NeedsData<V>>
	smartPanel &arrows(U &&u, V &&v, const char *name = "")
	{
		sameShape(u, v, "the directions of a flow");
		const smartDetail::Field field = {u.sizeX(), u.sizeY(), u.sizeZ()};
		addFlow(true, field, Numbers(std::forward<U>(u)), Numbers(std::forward<V>(v)), Numbers(), name, 0);
		return again<U, V>([this](const char *n, auto &&a, auto &&b) { this->arrows(std::move(a), std::move(b), n); });
	}
	template <typename U, typename V, typename W, typename = smartDetail::NeedsData<U>, typename = smartDetail::NeedsData<V>, typename = smartDetail::NeedsData<W>>
	smartPanel &arrows(U &&u, V &&v, W &&w, const char *name = "", int across = 12)
	{
		if (across < 1 || across > 200) smartFail("1 to 200 arrows fit next to each other, not %d", across);
		sameShape(u, v, "the directions of a flow");
		sameShape(u, w, "the directions of a flow");
		const smartDetail::Field field = {u.sizeX(), u.sizeY(), u.sizeZ()};
		addFlow(true, field, Numbers(std::forward<U>(u)), Numbers(std::forward<V>(v)), Numbers(std::forward<W>(w)), name, across);
		return again<U, V, W>([this, across](const char *n, auto &&a, auto &&b, auto &&c) { this->arrows(std::move(a), std::move(b), std::move(c), n, across); });
	}

	// a block of land from its heights, with row 0 at the far side. then, in any order:
	//     .water(heights)        the surface of water. it is dry where this is not above the ground
	//     .below(heights)        the top of another layer below ground. call it again for more, from the highest to the deepest
	//     .groundwater(heights)  the ground is wet below this
	//     .paint(values)         colors for the surface, instead of those of a landscape
	//     .cells(dx, dy)         the size of an element, in the unit of the heights
	//     .tall(2)               heights twice as large. without cells(): compared with what looks good
	// .cut() or the key C opens a corner of the block
	template <typename M, typename = smartDetail::NeedsData<M>>
	smartPanel &terrain(M &&heights, const char *name = "")
	{
		auto l = std::make_shared<Land>();
		if (heights.sizeX() < 2 || heights.sizeY() < 2 || heights.sizeZ() > 1 || heights.sizeW() > 1) smartFail("a terrain needs 2D data with at least 2 x 2 heights");
		l->nx = heights.sizeX(); l->ny = heights.sizeY();
		l->parts[smartDetail::groundPart] = Numbers(std::forward<M>(heights));
		Layer &layer = add(name, "terrain", smartDetail::landLayer);
		land = l;
		layer.draw = [this, l](Painter &p, const Plane &plane, const Layer &) { drawLand(p, plane.r, *l); };
		return again<M>([this](const char *n, auto &&a) { // water and the others stay
			const std::shared_ptr<Land> before = land;
			this->terrain(std::move(a), n);
			if (before && before->nx == land->nx && before->ny == land->ny)
			{
				Numbers ground = std::move(land->parts[smartDetail::groundPart]);
				*land = std::move(*before);
				land->parts[smartDetail::groundPart] = std::move(ground);
			}
		});
	}
	template <typename M, typename = smartDetail::NeedsData<M>>
	smartPanel &water(M &&heights) { Land &l = soil("water()"); l.parts[smartDetail::waterPart] = partOf(l, std::forward<M>(heights), "water()"); return *this; }
	template <typename M, typename = smartDetail::NeedsData<M>>
	smartPanel &groundwater(M &&heights) { Land &l = soil("groundwater()"); l.parts[smartDetail::wetPart] = partOf(l, std::forward<M>(heights), "groundwater()"); return *this; }
	template <typename M, typename = smartDetail::NeedsData<M>>
	smartPanel &paint(M &&values) { Land &l = soil("paint()"); l.parts[smartDetail::colorPart] = partOf(l, std::forward<M>(values), "paint()"); return *this; }
	template <typename M, typename = smartDetail::NeedsData<M>>
	smartPanel &below(M &&heights) { Land &l = soil("below()"); l.layers.push_back(partOf(l, std::forward<M>(heights), "below()")); return *this; }
	smartPanel &cells(float dx, float dy) { Land &l = soil("cells()"); if (!(dx > 0) || !(dy > 0)) smartFail("the size of an element must be larger than 0"); l.cellX = dx; l.cellY = dy; if (l.tall == 0) l.tall = 1; return *this; }
	smartPanel &tall(float factor) { Land &l = soil("tall()"); if (!(factor > 0)) smartFail("heights cannot be %g times as large", factor); l.tall = l.tall == 0 ? -factor : factor; return *this; }

	// a finished picture with your own colors, next to the charts. it can be moved and zoomed too
	template <typename M, typename = smartDetail::NeedsData<M>>
	smartPanel &picture(M &&p, const char *name = "")
	{
		if (!layers.empty() && !pictured) smartFail("a picture needs a panel of its own");
		auto watched = smartDetail::watch(std::forward<M>(p));
		const smartSize w = watched->seen.sizeX(), h = watched->seen.sizeY();
		if (watched->seen.size() == 0 || watched->seen.size() != w * h) smartFail("this is not a picture");
		Layer &l = add(name, "picture", smartDetail::mapLayer);
		follows(l, watched);
		pictured = true;
		l.measure = [w, h](Extent &e) { e.x0 = -0.5; e.x1 = w - 0.5; e.y0 = -0.5; e.y1 = h - 0.5; };
		l.draw = [watched](Painter &painter, const Plane &plane, const Layer &) {
			smartLaunch(smartDetail::paintPicture<uchar4>, {plane.r.w, plane.r.h}, watched->here(), painter.picture, plane);
		};
		return again<M>([this](const char *n, auto &&a) { this->picture(std::move(a), n); });
	}

	// a pipeline: boxes and arrows, with each layer, its shape and its time. a click on a box shows it alone, another click goes back.
	// the pipeline must live as long as the page
	template <typename T> smartPanel &pipeline(smartPipeline<T> &p, const char *name = "")
	{
		if (!layers.empty() && !stageAt) smartFail("a pipeline needs a panel of its own");
		Layer &l = add(name, "pipeline", smartDetail::mapLayer);
		pictured = true;
		auto plan = std::make_shared<std::shared_ptr<smartDetail::PipelinePlan<T>>>();
		stageAt = [plan](double x, double y) { return *plan ? (*plan)->boxAt(x, y) : -1; };
		l.draw = [this, plan, &p](Painter &to, const Plane &plane, const Layer &) {
			*plan = std::make_shared<smartDetail::PipelinePlan<T>>(p); // it can have new stages
			if (stage > p.size()) stage = -1;
			if (stage >= 0) (*plan)->drawLayer(to, stage, plane.r); else (*plan)->draw(to, plane.r);
		};
		return *this;
	}

	// ---- new data for a layer that is here already. its looks stay

	// the arrays as in the call that made the layer, and of the same types: line(x, y, "error") needs update("error", x, y).
	// without a name, layers are called "line", "image", "points" and so on.
	// a band and its line can have one name: then the arrays say which one is meant. of several that fit, it is the first
	template <typename... D, typename = typename std::enable_if<(sizeof...(D) > 0)>::type, typename = std::tuple<smartDetail::NeedsData<D>...>>
	smartPanel &update(const std::string &name, D &&... data)
	{
		typedef std::tuple<typename std::decay<D>::type...> Arrays;
		int which = -1;
		for (int i = 0; i < (int)layers.size(); i++)
		{
			if (layers[i].name != name) continue;
			const bool fits = layers[i].renew && layers[i].types == &smartDetail::TypeOf<Arrays>::tag;
			if (which < 0 || fits) which = i;
			if (fits) break;
		}
		if (which >= 0)
		{
			Layer &l = layers[which];
			if (!l.renew) smartFail("the layer \"%s\" has no arrays to update", name.c_str());
			if (l.types != &smartDetail::TypeOf<Arrays>::tag) smartFail("update(\"%s\", ...) needs as many arrays as the call that made it, and of the same types", name.c_str());
			Arrays arrays(given(std::forward<D>(data))...);
			const auto renew = l.renew; // it replaces itself
			const bool drawn = l.drawn;
			l.drawn = true;
			renewed = which;
			try { (*renew)(&arrays); }
			catch (...) { renewed = -1; layers[which].drawn = drawn; throw; } // it is checked before anything changes
			renewed = -1;
			return *this;
		}
		if constexpr (sizeof...(D) == 1 && (smartDetail::HasNumbers<typename std::decay<D>::type>::value && ...))
			if (partNamed(name) >= 0) { land->parts[partNamed(name)] = partOf(*land, given(std::forward<D>(data))..., name.c_str()); return *this; }
		smartFail("this panel has no layer \"%s\"", name.c_str());
	}

	// ---- how it looks. everything has a usual value

	// for the last chart that was added: .band(x, low, high).opacity(0.2f). from 0 to 1. an area keeps its line
	smartPanel &opacity(float o)
	{
		if (!(o >= 0 && o <= 1)) smartFail("opacity goes from 0 to 1, not %g", o);
		chart("opacity()").opacity = o;
		return *this;
	}
	smartPanel &color(uchar4 c) { Layer &l = chart("color()"); l.painted = true; l.paint = c; return *this; }
	// the color of the chart before it, for shades that belong together
	smartPanel &sameColor()
	{
		Layer &l = chart("sameColor()");
		for (int i = newest - 1; i >= 0; i--)
			if (layers[i].kind <= smartDetail::histogramLayer) { l.slot = layers[i].slot; l.painted = layers[i].painted; l.paint = layers[i].paint; return *this; }
		smartFail("sameColor() needs another chart before this one");
	}

	smartPanel &title(const std::string &text) { heading = text; return *this; }
	smartPanel &opens(const std::string &view) { further = view; return *this; } // a click on the title opens this view of the page
	smartPanel &axes(const std::string &x, const std::string &y) { nameX = x; nameY = y; return *this; }
	// for maps: what the first and the last edge of the data are in your units, such as meters
	smartPanel &axes(const std::string &x, const std::string &y, double x0, double x1, double y0, double y1)
	{
		if (!(x0 != x1) || !(y0 != y1)) smartFail("the ends of an axis must be different");
		units[0] = x0; units[1] = x1; units[2] = y0; units[3] = y1;
		return axes(x, y);
	}
	smartPanel &rangeX(double low, double high) { checkRange(low, high, logsX); fixed[0] = low; fixed[1] = high; return *this; }
	smartPanel &rangeY(double low, double high) { checkRange(low, high, logsY); fixed[2] = low; fixed[3] = high; return *this; }
	smartPanel &logX() { logsX = true; if (fixed[0] == fixed[0]) checkRange(fixed[0], fixed[1], true); return *this; }
	smartPanel &logY() { logsY = true; if (fixed[2] == fixed[2]) checkRange(fixed[2], fixed[3], true); return *this; }
	smartPanel &equal() { same = true; return *this; } // one unit is as long in x as in y
	smartPanel &cut(bool on = true) { cutting = on; return *this; } // a volume without one corner, to look inside
	smartPanel &note(double x, double y, const std::string &text) { notes.push_back({x, y, text}); return *this; } // text at a place in a chart
	smartPanel &clearNotes() { notes.clear(); return *this; }
	smartPanel &span(int columns, int rows = 1) { if (columns < 1 || rows < 1) smartFail("a panel covers at least one place"); spanX = columns; spanY = rows; return *this; }
	smartPanel &clear() { layers.clear(); newest = -1; notes.clear(); names.clear(); land.reset(); pictured = false; stageAt = nullptr; stage = -1; return *this; } // without its data. the looks stay

	// for drawing on a map or in a chart: true while the left button is held in this panel, with the element (or the place) under it.
	// from then on, only the right button moves this panel. button -1: always, for what is under the mouse. it is from the last window.show(page)
	bool mouse(smartSize &i, smartSize &j, int button = 0)
	{
		double x, y;
		if (!mouse(x, y, button)) return false;
		const smartSize a = (smartSize)floor(x + 0.5), b = (smartSize)floor(y + 0.5);
		if (isMap()) { const Extent e = extent(); if (a < 0 || b < 0 || a >= e.x1 || b >= e.y1) return false; }
		i = a; j = b;
		return true;
	}
	bool mouse(double &x, double &y, int button = 0)
	{
		if (button >= 0) mine = true;
		if (button < 0 ? !over : !held) return false;
		x = overX; y = overY;
		return true;
	}

	void reset() { moved = false; if (started) camera = start; style = -1; } // as before moving and zooming
	void show(const char *name, bool on = true)
	{
		bool found = false;
		for (Layer &l : layers) if (l.name == name) found = true;
		if (found) for (size_t i = 0; i < layers.size(); i++) if (layers[i].name == name && layers[i].shown != on) { if (on || !is3D()) switchLayer(i); else layers[i].shown = false; }
		if (!found) smartFail("this panel has no layer \"%s\"", name);
	}
	bool isShown(const char *name) const { for (const Layer &l : layers) if (l.name == name) return l.shown; return false; }

	// the part of the chart that was drawn last, and the pixel of a place in it
	double lowX() const { return plane.x.back(0); }
	double highX() const { return plane.x.back(1); }
	double lowY() const { return plane.y.back(0); }
	double highY() const { return plane.y.back(1); }
	void pixelOf(double x, double y, double &i, double &j) const { i = plane.px(x); j = plane.py(y); }

private:
	void drawLand(Painter &p, Rect r, Land &l)
	{
		using namespace smartDetail;
		const smartSize planes = layerPart + (smartSize)l.layers.size();
		if (l.all.sizeZ() != planes || l.all.device() != smartCurrentDevice()) { auto fresh = smartOwn<float>(l.nx, l.ny, planes); swap(l.all, fresh); }
		double low = INFINITY, high = -INFINITY, groundLow = INFINITY, groundHigh = -INFINITY;
		LandLook look = {};
		for (int k = 0; k < planes; k++)
		{
			Numbers &part = k < layerPart ? l.parts[k] : l.layers[k - layerPart];
			if (part.size() == 0) continue;
			l.all.slice(k, 1) = part.here();
			if (k == groundPart) part.range(false, groundLow, groundHigh);
			else if (k == waterPart) { double a = INFINITY; part.range(false, a, high); } // it may be anything where it is dry
			else if (k != colorPart) { double b = -INFINITY; part.range(false, low, b); }
		}
		low = fmin(low, groundLow); high = fmax(high, groundHigh);
		if (!(low <= high)) smartFail("this terrain has no heights: all of them are NaN");
		look.water = l.parts[waterPart].size() > 0; look.wet = l.parts[wetPart].size() > 0; look.colored = l.parts[colorPart].size() > 0;
		if (look.colored) look.range = rangeOf(l.parts[colorPart].here(), NAN, NAN);
		look.layers = (int)l.layers.size();
		const double wide = l.nx * l.cellX, deep = l.ny * l.cellY, longest = fmax(wide, deep), relief = groundHigh > groundLow ? groundHigh - groundLow : fmax(high - low, 1e-6);
		look.wide = (float)(wide / longest); look.deep = (float)(deep / longest);
		look.scale = (float)(l.tall > 0 ? 2 * l.tall / longest : 0.35 / relief * (l.tall < 0 ? -l.tall : 1));
		look.low = (float)groundLow;
		look.top = (float)((high - groundLow) * look.scale + 0.001);
		look.floor = (float)((low - groundLow) * look.scale - 0.12);
		look.cut = cutting; look.cutX = look.wide * 0.1f; look.cutZ = look.deep * 0.1f;
		smartLaunch(paintLand<float>, {r.w, r.h}, l.all, p.picture, r, eyeOf(seen, r.w, r.h), look);
		if (look.colored && r.w > 260 && r.h > 120) drawBar(p, {r.x + r.w - 82, r.y + 24, 12, r.h - 48}, look.range, smartHeat, 0);
	}
	static void checkRange(double low, double high, bool logs)
	{
		if (!(low < high) || (logs && !(low > 0))) smartFail("the range from %g to %g is not possible%s", low, high, logs ? " with a logarithm" : "");
	}
	smartPanel &addPoints(Numbers x, Numbers y, Numbers values, const char *name)
	{
		sameSize(x.size(), y.size(), "x and y of a scatter chart");
		if (values.size() > 0) sameSize(x.size(), values.size(), "points and their values");
		auto a = std::make_shared<Numbers>(std::move(x)), b = std::make_shared<Numbers>(std::move(y)), c = std::make_shared<Numbers>(std::move(values));
		Layer &l = add(name, "points", smartDetail::pointLayer);
		follows(l, a, b, c);
		l.valued = c->size() > 0;
		l.measure = [this, a, b](Extent &e) { a->range(logsX, e.x0, e.x1); b->range(logsY, e.y0, e.y1); };
		l.draw = [a, b, c](Painter &p, const Plane &plane, const Layer &me) {
			const smartSize n = a->size();
			const uchar4 color = me.color();
			if (n == 0) return;
			if (n > 20000 && c->size() == 0)
			{
				smartLaunch(smartDetail::countPoints<float>, n, a->here(), b->here(), p.ink, plane);
				const smartStats s = smartMeasure(p.ink.slice(plane.r.y, plane.r.h));
				smartLaunch(smartDetail::useCounts<uchar4>, {plane.r.w, plane.r.h}, p.ink, p.picture, plane.r, color, (float)s.high, me.strength(1));
				return;
			}
			const float radius = n > 20000 ? 1.0f : n > 3000 ? 1.5f : n > 500 ? 2.5f : 4;
			const smartMemory<const float> v = c->here();
			smartDetail::PointLook look = {plane, radius, color, c->size() > 0 ? smartDetail::rangeOf(v, NAN, NAN) : smartDetail::Range{0, 1}, c->size() > 0};
			smartLaunch(smartDetail::inkPoints<float>, n, a->here(), b->here(), v, p.ink, look);
			const_cast<Layer &>(me).range = look.range;
			p.apply(plane.r, me.strength(1));
		};
		return *this;
	}
	Layer &chart(const char *what)
	{
		if (newest < 0 || newest >= (int)layers.size() || layers[newest].kind > smartDetail::histogramLayer) smartFail("%s comes right after a chart: page[0].line(y).%s", what, what);
		return layers[newest];
	}
	void addArea(Numbers x, Numbers y, const char *name)
	{
		auto a = std::make_shared<Numbers>(std::move(x)), b = std::make_shared<Numbers>(std::move(y));
		Layer &l = add(name, "area", smartDetail::bandLayer);
		follows(l, a, b);
		l.measure = [this, a, b](Extent &e) {
			if (a->size() > 0) a->range(logsX, e.x0, e.x1);
			else if (b->size() > 0) { e.x0 = fmin(e.x0, 0); e.x1 = fmax(e.x1, logsX ? log10((double)b->size()) : b->size() - 1.0); }
			b->range(logsY, e.y0, e.y1);
			if (!logsY && b->size() > 0) { e.y0 = fmin(e.y0, 0); e.y1 = fmax(e.y1, 0); }
		};
		l.draw = [a, b](Painter &p, const Plane &plane, const Layer &me) {
			if (b->size() < 2) return;
			const auto x = a->here(), y = b->here();
			const smartMemory<const float> none(NULL, 0, 1, 1, 1, y.device());
			smartLaunch(smartDetail::inkBand<float>, y.size(), x, none, y, p.ink, plane, me.color());
			p.apply(plane.r, me.strength(0.3f));
			smartLaunch(smartDetail::inkLines<float>, y.size() - 1, x, y, p.ink, plane, 2.0f, me.color());
			p.apply(plane.r);
		};
	}
	smartPanel &addLine(Numbers x, Numbers y, const char *name)
	{
		auto a = std::make_shared<Numbers>(std::move(x)), b = std::make_shared<Numbers>(std::move(y));
		Layer &l = add(name, "line", smartDetail::lineLayer);
		follows(l, a, b);
		l.measure = [this, a, b](Extent &e) {
			if (a->size() > 0) a->range(logsX, e.x0, e.x1);
			else if (b->size() > 0) { e.x0 = fmin(e.x0, 0); e.x1 = fmax(e.x1, logsX ? log10((double)b->size()) : b->size() - 1.0); }
			b->range(logsY, e.y0, e.y1);
		};
		l.draw = [a, b](Painter &p, const Plane &plane, const Layer &me) {
			if (b->size() < 2) return;
			smartLaunch(smartDetail::inkLines<float>, b->size() - 1, a->here(), b->here(), p.ink, plane, 2.0f, me.color());
			p.apply(plane.r, me.strength(1));
		};
		return *this;
	}
};

// the triangles where 3D data crosses a level: three points for each, from -1 to 1 like in a scene. their order can change
template <typename T, int location>
smartMemory<float3> smartTriangles(const smartMemory<T, location> &volume, float level)
{
	(void)smartDetail::volumeStyle(volume, smartSurface, level, 0, 1); // checks it
	auto watched = smartDetail::watch(volume);
	const auto here = watched->here();
	typedef typename std::remove_const<T>::type Plain;
	typedef smartDetail::KeepTriangles<float3, unsigned long long> Keep;
	const smartDetail::Field field = {volume.sizeX(), volume.sizeY(), volume.sizeZ()};
	auto count = smartOwn<unsigned long long>(1);
	smartMemory<float3> triangles;
	for (int round = 0; round < 2; round++)
	{
		count = std::vector<unsigned long long>(1, 0);
		smartLaunch((smartDetail::march<Plain, Keep>), {field.nx + 1, field.ny + 1, field.nz + 1}, here, level, Keep{smartView<float3, smartWrite>(triangles), smartView<unsigned long long, smartWrite>(count), field});
		const smartSize n = (smartSize)count.get(0);
		if (n == 0 || round == 1) break;
		triangles = smartOwn<float3>(n * 3);
	}
	return triangles;
}

////////////////////////////////////////////////////////////////////////////////
// panels in columns and rows. page[0] is at the top left

class smartPage
{
	typedef smartDetail::Rect Rect;
	int columns, rows, only = -1;
	bool live = false; // a window moves the time
	bool help = false, wasLeft = false, wasRight = false;
	double lastX = 0, lastY = 0;
	int grabbed = -1; // the panel where a mouse button was pressed
	std::vector<std::unique_ptr<smartPanel>> panels;
	std::shared_ptr<smartDetail::PageCursor> cursor; // all views share it
	smartDetail::Painter painter;
	smartDetail::PageInput input;

	// views: other pages behind this one
	smartPage *parent = NULL;
	std::string called = "main";
	std::vector<std::unique_ptr<smartPage>> views;
	int opened = -1; // -1: this page itself
	struct Tab { Rect r; int view; };
	std::vector<Tab> tabs;

	// from one picture to the next
	enum Passing { still, fading, opening, closing } passing = still;
	double passed = 0, takes = 0.35;
	Rect place = {0, 0, 0, 0}; // where the inner picture starts or ends
	smartMemory<uchar4> old, fresh;

	// in GLFW, 340 is shift, 266 and 267 page up and down, 258 and 259 tab and backspace
	int keys[smartActions] = {'W', 'S', 'A', 'D', 'E', 'Q', 340, 266, 267, 'X', 'Y', 'Z', 'V', 'C', 'M', 'R', 'H', 258, 259, '1', '2', '3', '4', '5', '6', '7', '8', '9'};

	smartPage &root() { return parent != NULL ? *parent : *this; }
	template <typename F> void each(F &&f) { for (auto &p : panels) f(*p); for (auto &v : views) v->each(f); }
	smartPage &front() { return opened < 0 ? *this : *views[opened]; }
	int under(double x, double y) const
	{
		for (size_t i = 0; i < panels.size(); i++) if ((only < 0 || only == (int)i) && panels[i]->whole.has(x, y)) return (int)i;
		return -1;
	}
	int find(const std::string &name) const
	{
		for (size_t i = 0; i < views.size(); i++) if (views[i]->called == name) return (int)i;
		return -1;
	}
	void keep(smartMemory<uchar4> &to)
	{
		const auto &from = painter.picture;
		if (to.sizeX() != from.sizeX() || to.sizeY() != from.sizeY() || to.device() != from.device()) to.clean(); // = makes it again
		to = from;
	}
	void pass(Passing how, Rect r)
	{
		if (takes <= 0 || painter.picture.size() == 0) return;
		keep(old); // what was seen last
		passing = r.w > 0 && r.h > 0 ? how : fading;
		place = r;
		passed = 0;
	}
	void openView(int v)
	{
		if (v == opened) return;
		// it grows out of the panel that leads to it, and goes back there
		const int from = opened;
		Rect r = {0, 0, 0, 0};
		if (from < 0 || v < 0) for (auto &p : panels) if (p->further == views[v < 0 ? from : v]->called) r = p->whole;
		pass(v < 0 ? closing : opening, r);
		opened = v;
		grabbed = -1;
	}
public:
	explicit smartPage(int _columns = 1, int _rows = 1) : columns(_columns), rows(_rows), cursor(new smartDetail::PageCursor)
	{
		if (columns < 1 || rows < 1 || columns * rows > 64) smartFail("a page has 1 to 64 panels, not %d x %d", columns, rows);
		for (int i = 0; i < columns * rows; i++) { panels.emplace_back(new smartPanel); panels.back()->cursor = cursor.get(); }
	}
	smartPage(const smartPage &) = delete; // its views know where it is
	smartPage &operator=(const smartPage &) = delete;

	smartPanel &operator[](int i)
	{
		if (i < 0 || i >= (int)panels.size()) smartFail("this page has the panels 0 to %d, not %d", (int)panels.size() - 1, i);
		return *panels[i];
	}
	int size() const { return (int)panels.size(); }

	// new data for a layer in any panel, also of a view: page.update("error", steps, errors). names that occur twice: use page[i].update()
	template <typename... D, typename = typename std::enable_if<(sizeof...(D) > 0)>::type, typename = std::tuple<smartDetail::NeedsData<D>...>>
	smartPage &update(const std::string &name, D &&... data)
	{
		smartPanel *found = NULL;
		int count = 0;
		root().each([&](smartPanel &p) { if (p.has(name)) { found = &p; count++; } });
		if (count == 0) smartFail("this page has no layer \"%s\"", name.c_str());
		if (count > 1) smartFail("%d panels have a layer \"%s\". give them different names, or use page[i].update()", count, name.c_str());
		found->update(name, std::forward<D>(data)...);
		return *this;
	}
	// the next step of a simulation: exchanges the two arrays, like swap(now, next), and all layers that show one of them,
	// or a slice of it, show the other. so with page.update(now, next) after each step, what shows now always shows the newest
	template <typename T, int location>
	smartPage &update(smartMemory<T, location> &now, smartMemory<T, location> &next)
	{
		if (now.sizeX() != next.sizeX() || now.sizeY() != next.sizeY() || now.sizeZ() != next.sizeZ() || now.sizeW() != next.sizeW()) smartFail("update(now, next) needs two arrays of the same shape");
		const smartDetail::Exchange x = {(const char *)now.data(), (const char *)next.data(), (size_t)now.size() * sizeof(T)};
		swap(now, next);
		if (x.a != x.b) root().each([&](smartPanel &p) { p.follow(x); });
		return *this;
	}
	void showOnly(int i) { if (i >= 0) (*this)[i]; only = i; } // one panel on the whole page. -1: all
	void reset() { for (auto &p : panels) p->reset(); only = -1; }

	// more panels under a name, behind this page. its names are at the top of the window, for the mouse.
	// the first call makes a view, later ones find it: smartPage &details = page.view("details", 2, 1);
	smartPage &view(const std::string &name, int _columns = 1, int _rows = 1)
	{
		if (parent != NULL) smartFail("views belong to the page, not to another view");
		if (name.empty() || name == called) smartFail("a view needs a name of its own, not \"%s\"", name.c_str());
		int v = find(name);
		if (v < 0)
		{
			views.emplace_back(new smartPage(_columns, _rows));
			v = (int)views.size() - 1;
			smartPage &fresh = *views[v];
			fresh.called = name;
			fresh.parent = this;
			fresh.cursor = cursor;
			for (auto &p : fresh.panels) p->cursor = cursor.get();
		}
		return *views[v];
	}
	void name(const std::string &text) { called = text; } // of the first view. usually "main"
	void open(const std::string &name) // like a click. the name of the page itself goes back to it
	{
		if (parent != NULL) return parent->open(name);
		const int v = find(name);
		if (v < 0 && name != called) smartFail("this page has no view \"%s\"", name.c_str());
		openView(v);
	}
	const std::string &opens() const { return opened < 0 ? called : views[opened]->called; } // the view that is seen
	void transition(double seconds) { takes = seconds; } // between views. 0: none

	// your own key for an action: a letter, a digit, or a key of GLFW such as GLFW_KEY_UP. 0: none.
	// if another action had this key, that one has none now
	void key(smartAction action, int k)
	{
		if (parent != NULL) return parent->key(action, k); // all views have the same keys
		if (action < 0 || action >= smartActions) smartFail("there is no action %d for keys", (int)action);
		if (k >= 'a' && k <= 'z') k += 'A' - 'a';
		for (int &other : keys) if (k != 0 && other == k) other = 0;
		keys[action] = k;
	}
	int key(smartAction action) const { return parent != NULL ? parent->key(action) : action >= 0 && action < smartActions ? keys[action] : 0; }
	void noKeys() { for (int &k : keys) k = 0; } // the mouse still works

	// the point where the slices meet
	void choose(smartSize x, smartSize y, smartSize z) { const smartSize v[3] = {x, y, z}; for (int a = 0; a < 3; a++) if (cursor->shape[a] > 0) panels[0]->setCursor(a, v[a]); }
	smartSize chosenX() const { return cursor->at[0]; }
	smartSize chosenY() const { return cursor->at[1]; }
	smartSize chosenZ() const { return cursor->at[2]; }

	// ready-made: a volume from three sides, and in 3D with a corner cut out. for a page of 2 x 2, or the first 4 panels
	template <typename T, int location>
	void explore(const smartMemory<T, location> &volume, float level = NAN, float low = NAN, float high = NAN)
	{
		if (panels.size() < 4) smartFail("explore() needs a page with 4 panels: smartPage page(2, 2)");
		(*this)[0].title("from above, along y").slice(volume, smartAlongY, "", smartGray, low, high);
		(*this)[1].title("in 3D").volume(volume, smartSurface, level, "", low, high).cut();
		(*this)[2].title("from the front, along z").slice(volume, smartAlongZ, "", smartGray, low, high);
		(*this)[3].title("from the side, along x").slice(volume, smartAlongX, "", smartGray, low, high);
	}

	// draws the page on the current GPU. the picture belongs to the page, and is valid until the next one
	smartMemory<uchar4> draw(smartSize w, smartSize h)
	{
		passing = still;
		return paint(w, h, 0);
	}
	// for windows: with everything that moves by itself
	smartMemory<uchar4> drawMoving(smartSize w, smartSize h) { return paint(w, h, input.seconds > 0 ? input.seconds : 1e-6); }

	// for films: the next picture, this many seconds after the last one. what a window shows at the same time stays as it is
	smartMemory<uchar4> drawFrame(smartSize w, smartSize h, double seconds)
	{
		if (!live) { painter.time += seconds; passed += seconds; return paint(w, h, seconds); }
		live = false;
		const Passing before = passing;
		passing = still;
		auto picture = paint(w, h, 1e-6);
		passing = before;
		return picture;
	}

	// for windows: moves, zooms and switches what is under the mouse
	void react(const smartDetail::PageInput &in)
	{
		const bool began = (in.left && !wasLeft) || (in.right && !wasRight);
		smartPage &f = front();
		if (began) grabbed = f.under(in.x, in.y);
		if (!in.left && !in.right) grabbed = -1;
		const int target = grabbed >= 0 ? grabbed : in.left || in.right ? -1 : f.under(in.x, in.y);
		const double dx = began ? 0 : in.x - lastX, dy = began ? 0 : in.y - lastY;
		painter.time += in.seconds;
		live = true;
		for (auto &p : f.panels) { p->over = false; if (!in.left) p->held = false; }
		passed += in.seconds;
		if (target >= 0 && f.panels[target]->react(in, dx, dy, began && in.left)) pass(fading, {0, 0, 0, 0});
		if (in.does[smartHelp]) help = !help;
		if (in.does[smartOnePanel] && target >= 0 && f.panels.size() > 1)
		{
			const Rect r = f.only < 0 ? f.panels[target]->whole : f.panels[target]->usual;
			pass(f.only < 0 ? opening : closing, r);
			f.only = f.only < 0 ? target : -1;
		}
		int next = opened;
		if (began && in.left)
		{
			for (const Tab &t : tabs) if (t.r.has(in.x, in.y)) next = t.view;
			if (target >= 0 && f.panels[target]->titlePlace.has(in.x, in.y) && !f.panels[target]->further.empty()) next = find(f.panels[target]->further);
		}
		if (in.does[smartNextView] && !views.empty()) next = opened + 1 < (int)views.size() ? opened + 1 : -1;
		if (in.does[smartMainView]) next = -1;
		openView(next);
		wasLeft = in.left; wasRight = in.right; lastX = in.x; lastY = in.y;
		input = in;
	}

private:
	smartMemory<uchar4> paint(smartSize w, smartSize h, double seconds)
	{
		using namespace smartDetail;
		checkSize(w, h);
		painter.prepare(w, h);
		painter.seconds = seconds;
		int top = 0;
		tabs.clear();
		if (!views.empty())
		{
			top = 28;
			int x = 6;
			for (int v = -1; v < (int)views.size(); v++)
			{
				const std::string &text = v < 0 ? called : views[v]->called;
				const Rect r = {x, 0, textWide(text) + 16, top - 2};
				if (v == opened) painter.boxes.push_back({r, background(), 1});
				painter.write(x + 8, 7, text, v == opened ? strongText() : weakText());
				tabs.push_back({r, v});
				x += r.w + 6;
			}
			painter.draw(painter.boxes);
			painter.drawText();
		}
		if ((int)h > top) front().drawPanels(painter, {0, top, (int)w, (int)h - top}, input, *this);
		if (help) drawHelp((int)w);
		if (passing != still)
		{
			const float t = takes > 0 ? (float)(passed / takes) : 1;
			if (t >= 1 || old.sizeX() != w || old.sizeY() != h || old.device() != painter.picture.device()) passing = still;
			else
			{
				const float s = t * t * (3 - 2 * t), grown = passing == closing ? 1 - s : passing == opening ? s : 1;
				const float x = place.x * (1 - grown), y = place.y + (top - place.y) * grown, wide = place.w + (w - place.w) * grown, high = place.h + (h - top - place.h) * grown;
				keep(fresh);
				if (passing == closing) smartLaunch(passOver<uchar4>, {w, h}, fresh, old, painter.picture, x, y, wide, high, 1 - s, top);
				else smartLaunch(passOver<uchar4>, {w, h}, old, fresh, painter.picture, x, y, wide, high, passing == opening ? (t * 2.5f < 1 ? t * 2.5f : 1) : s, top);
			}
		}
		return painter.picture.borrow();
	}
	void drawPanels(smartDetail::Painter &painter, Rect area, const smartDetail::PageInput &input, const smartPage &whole)
	{
		const int w = area.w, h = area.h, half = columns * rows > 1 ? 2 : 0;
		std::vector<bool> covered(panels.size(), false);
		for (int i = 0; i < (int)panels.size(); i++)
		{
			smartPanel &p = *panels[i];
			if (!p.further.empty() && whole.find(p.further) < 0) smartFail("a panel opens the view \"%s\", but the page has no view with this name", p.further.c_str());
			p.whole = {0, 0, 0, 0};
			if (covered[i])
			{
				if (!p.layers.empty()) smartFail("page[%d] cannot be seen, because a panel with span() covers it. numbers count places: after page[0].span(2) comes page[2]", i);
				continue;
			}
			const int x = i % columns, y = i / columns, x1 = x + p.spanX < columns ? x + p.spanX : columns, y1 = y + p.spanY < rows ? y + p.spanY : rows;
			for (int k = y; k < y1; k++) for (int j = x; j < x1; j++) covered[j + columns * k] = true;
			Rect r = {w * x / columns + (x > 0 ? half : 0), h * y / rows + (y > 0 ? half : 0), 0, 0};
			r.w = w * x1 / columns - (x1 < columns ? half : 0) - r.x; r.h = h * y1 / rows - (y1 < rows ? half : 0) - r.y;
			r.x += area.x; r.y += area.y;
			p.usual = r;
			if (only < 0 || i == only) p.draw(painter, only < 0 ? r : area, input);
		}
	}
	static std::string nameOf(int k)
	{
		static const struct { int key; const char *name; } others[] = {{32, "space"}, {257, "enter"}, {258, "tab"}, {259, "backspace"}, {260, "insert"}, {261, "delete"}, {262, "right"}, {263, "left"}, {264, "down"}, {265, "up"},
			{266, "page up"}, {267, "page down"}, {268, "home"}, {269, "end"}, {340, "shift"}, {341, "ctrl"}, {342, "alt"}, {344, "right shift"}, {345, "right ctrl"}, {346, "right alt"}};
		if (k > 32 && k < 127) return std::string(1, (char)k);
		if (k >= 290 && k <= 314) return "F" + std::to_string(k - 289);
		for (const auto &o : others) if (o.key == k) return o.name;
		return "key " + std::to_string(k);
	}
	void drawHelp(int w) // with the keys that are really used
	{
		using namespace smartDetail;
		static const struct { int first, last; const char *what; } groups[] = {{smartFlyForward, smartFlyDown, "fly in 3D"}, {smartLookAround, smartLookAround, "and drag: look around"}, {smartNextSlice, smartLastSlice, "through the slices"},
			{smartLookX, smartLookZ, "look along x, y, z"}, {smartNextStyle, smartNextStyle, "style of a volume"}, {smartCut, smartCut, "cut a corner out"}, {smartLayer1, smartLayer9, "layers on and off"},
			{smartOnePanel, smartOnePanel, "only this panel"}, {smartReset, smartReset, "back to the start"}, {smartHelp, smartHelp, "this help"}, {smartNextView, smartMainView, "next view, main view"}};
		std::vector<std::pair<std::string, std::string>> lines = {{"drag", "move, turn, choose on slices"}, {"right drag", "move, in slices and 3D"}, {"scroll", "zoom"}};
		for (const auto &g : groups)
		{
			std::string text;
			bool usual = g.first == smartLayer1;
			for (int a = g.first; a <= g.last; a++)
			{
				if (keys[a] != 0) text += (text.empty() ? "" : " ") + nameOf(keys[a]);
				usual = usual && keys[a] == '1' + a - g.first;
			}
			if (usual) text = "1 to 9";
			if (!text.empty() && (g.first != smartNextView || !views.empty())) lines.push_back({text, g.what});
		}
		size_t left = 0, right = 0;
		for (const auto &l : lines) { left = left > l.first.size() ? left : l.first.size(); right = right > l.second.size() ? right : l.second.size(); }
		const int wide = (int)(left + right + 2) * letterWide + 24, x = (w - wide) / 2 > 4 ? (w - wide) / 2 : 4;
		painter.boxes.push_back({{x, 30, wide, (int)lines.size() * lineHigh + 20}, make_uchar4(0, 0, 0, 255), 0.85f});
		for (size_t i = 0; i < lines.size(); i++)
		{
			painter.write(x + 12, 42 + (int)i * lineHigh, lines[i].first, strongText());
			painter.write(x + 12 + (int)(left + 2) * letterWide, 42 + (int)i * lineHigh, lines[i].second, weakText());
		}
		painter.draw(painter.boxes);
		painter.drawText();
	}
};

// a pipeline as a picture: boxes and arrows, with each layer, its shape and its time. without a size, there is room for everything
template <typename T> smartMemory<uchar4> smartDrawPipeline(smartPipeline<T> &p, smartSize w = 0, smartSize h = 0)
{
	smartDetail::PipelinePlan<T> plan(p);
	if (w <= 0 || h <= 0) plan.usualSize(w, h);
	smartDetail::checkSize(w, h);
	smartDetail::Painter painter;
	painter.prepare(w, h);
	const smartDetail::Rect all = {0, 0, (int)w, (int)h};
	painter.fill(all, smartDetail::background());
	plan.draw(painter, all);
	painter.drawText();
	smartWait(); // the lists of the painter are freed here
	return std::move(painter.picture);
}
template <typename T> void smartSave(smartPipeline<T> &p, const char *path, smartSize w = 0, smartSize h = 0) { smartSave(smartDrawPipeline(p, w, h), path); }

// a page as a .png or .ppm picture
inline void smartSave(smartPage &page, const char *path, smartSize w = 1400, smartSize h = 900) { smartSave(page.draw(w, h), path); }

SMART_END
