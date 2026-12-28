// A flood on real or made-up terrain, live, in 3D. Fly around, build a dam, fill it, and break it.
//
//     floodExample                       a valley with a dam and a town. the keys are printed when it starts
//     floodExample N36W113.hgt           real terrain: any file of the SRTM elevation data
//     floodExample picture out.png 120   without a window: the valley, 120 seconds after the dam breaks
//     floodExample check                 compares the physics with exact solutions
//
// It is made to understand floods, not to plan for them: that needs measured river beds and calibration.
#include "smartCuda_lib/smartCuda_window.h"
#include <algorithm>
#include <chrono>
#include <string>

#ifdef SMART_CUDA
#define KEEP __device__
#else
#define KEEP inline
#endif

// ---- the terrain

struct Cell { float w, h; }; // the size of a cell in meters

smartAnywhere float randomAt(int i, int j, int seed)
{
	unsigned int v = (unsigned int)i * 374761393u + (unsigned int)j * 668265263u + (unsigned int)seed * 2246822519u;
	v = (v ^ (v >> 13)) * 1274126177u;
	return ((v ^ (v >> 16)) & 0xFFFFFF) / 16777216.0f;
}
smartAnywhere float smoothRandom(float x, float y, int seed)
{
	const int i = (int)floorf(x), j = (int)floorf(y);
	float u = x - i, v = y - j;
	u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v);
	return (1 - v) * ((1 - u) * randomAt(i, j, seed) + u * randomAt(i + 1, j, seed)) + v * ((1 - u) * randomAt(i, j + 1, seed) + u * randomAt(i + 1, j + 1, seed));
}
static smartMemory<float> makeLand(int w, int h, int seed)
{
	auto land = smartOwn<float>(w, h);
	smartFor2D(i, j, w, h, land)
	{
		float height = 0, size = 60, x = i / 60.0f, y = j / 60.0f;
		for (int k = 0; k < 6; k++) { height += size * smoothRandom(x, y, seed + k); x *= 2; y *= 2; size *= 0.5f; }
		land(i, j) = height;
	};
	return land;
}

// where the river of the valley runs, and how wide the flat land beside it is, in meters
smartAnywhere float riverAt(float x) { return 1500 + 260 * sinf(x / 520 + 0.6f) + 90 * sinf(x / 210); }
smartAnywhere float flatAt(float x) { const float t = fminf(fmaxf((x - 1550) / 900, 0), 1); return 45 + 330 * t * t * (3 - 2 * t); }
const float DAM = 1450, TOWN = 2900, CREST = 88; // the first two in meters from the left

// the height of the house at a place, 0 if there is none
smartAnywhere float houseAt(float x, float y)
{
	const float tx = x - TOWN, ty = y - riverAt(TOWN + 400), away = fabsf(y - riverAt(x));
	if (tx < 0 || tx > 800 || fabsf(ty) > 420 || away < 45 || away > flatAt(x) - 10) return 0;
	const int a = (int)floorf(tx / 40), b = (int)floorf((ty + 1000) / 35); // streets between them
	const float inX = tx - 40 * a, inY = ty + 1000 - 35 * b;
	return inX > 13 && inY > 13 && randomAt(a, b, 77) > 0.25f ? 6 + 14 * randomAt(a, b, 78) * randomAt(a, b, 79) : 0;
}

// 5 km of a valley. the river comes from the left, through a narrow place, to a wide one with a town
static smartMemory<float> makeValley(int w, int h, Cell cell)
{
	auto land = smartOwn<float>(w, h);
	smartFor2D(i, j, w, h, land)
	{
		const float x = i * cell.w, y = j * cell.h, away = fabsf(y - riverAt(x)), flat = flatAt(x);
		float height = 45 - 0.009f * x + 0.06f * fmaxf(0, 900 - x);                  // down to the right
		height -= 5 / (1 + expf((away - 14) / 3));                                    // the river bed
		const float side = fmaxf(0, away - flat);
		float hills = 0, size = 1, u = x / 420 + 9, v = y / 420 + 9;
		for (int k = 0; k < 7; k++) { hills += size * smoothRandom(u, v, k); u *= 2; v *= 2; size *= 0.48f; }
		height += side * 0.42f * (0.5f + 0.5f * hills) * (1 / (1 + side / 900)) + 1.5f * (hills - 1) * fminf(1, away / 60);
		height += houseAt(x, y);
		land(i, j) = fmaxf(height, 0);
	};
	return land;
}

const float G = 9.81f, DRY = 1e-4f; // water thinner than DRY meters does not move

// everything that a step needs to know
struct World
{
	Cell cell;
	float roughness;          // Manning's n: 0.03 for a river, 0.1 for a forest
	float rain;               // meters per second
	float inflow;             // the water of a spring in the disk below, in meters per second
	float springX, springY, springSize;
	bool open;                // does water leave at the edges of the map?
	double end;               // stop exactly here
};

// atomicMax has no float. the bits of positive floats have the same order as the numbers
smartAnywhere int bitsOf(float v) { union { float f; int i; } both; both.f = v; return both.i; }
smartAnywhere float floatOf(int v) { union { float f; int i; } both; both.i = v; return both.f; }

// a file of SRTM: one degree of the earth, as 16-bit numbers from north to south. its name says where: N36W113.hgt
static smartMemory<float> readLand(const char *path, int widest, Cell &cell)
{
	FILE *file = fopen(path, "rb");
	if (file == NULL) smartFail("cannot open %s", path);
	std::vector<unsigned char> bytes;
	unsigned char part[65536];
	for (size_t n; (n = fread(part, 1, sizeof(part), file)) > 0;) bytes.insert(bytes.end(), part, part + n);
	fclose(file);
	const int side = bytes.size() == 2 * 3601 * 3601 ? 3601 : bytes.size() == 2 * 1201 * 1201 ? 1201 : 0;
	if (side == 0) smartFail("%s is not an elevation file of SRTM, with 3601 x 3601 or 1201 x 1201 numbers", path);
	const int k = (side + widest - 1) / widest, n = side / k; // the average of k x k
	std::vector<float> v((size_t)n * n);
	int missing = 0;
	for (int j = 0; j < n; j++)
		for (int i = 0; i < n; i++)
		{
			float sum = 0;
			int count = 0;
			for (int b = 0; b < k; b++) for (int a = 0; a < k; a++)
			{
				const size_t at = 2 * ((size_t)(j * k + b) * side + i * k + a);
				const short height = (short)(bytes[at] << 8 | bytes[at + 1]);
				if (height > -1000) { sum += height; count++; }
			}
			if (count == 0) missing++;
			v[(size_t)j * n + i] = count > 0 ? sum / count : 0;
		}
	if (missing > 0) printf("%d cells have no data: they are 0 m high here\n", missing);
	const char *name = path;
	for (const char *c = path; *c; c++) if (*c == '/' || *c == '\\') name = c + 1;
	const float latitude = name[0] == 'N' || name[0] == 'S' ? (float)atoi(name + 1) + 0.5f : 0;
	cell.h = 111320.0f / (side - 1) * k;
	cell.w = cell.h * cosf(latitude * 3.14159265f / 180);
	auto land = smartOwn<float>(n, n);
	land = v;
	return land;
}

// ---- the physics: shallow water equations, with finite volumes.
// a cell is a float4: x depth, y and z depth times speed to the right and down, w height of the ground

struct Side { float h, u, v, z; }; // depth, speed through the face, speed along it, ground
struct Flux { float mass, left, right, along; }; // left and right: momentum for both cells. it includes the push of the ground

// what flows through the face between two cells (HLL). the ground between them is made as in Chen and Noelle (2017):
// a lake stays at rest, and thin water still runs down a steep slope
smartAnywhere Flux flow(Side l, Side r)
{
	const float z = fminf(fmaxf(l.z, r.z), fminf(l.h + l.z, r.h + r.z));
	const float a = fminf(l.h, fmaxf(0, l.h + (l.z - z))), b = fminf(r.h, fmaxf(0, r.h + (r.z - z)));
	Flux f = {0, 0, 0, 0};
	if (a > 0 || b > 0)
	{
		const float cl = sqrtf(G * a), cr = sqrtf(G * b);
		const float first = a <= 0 ? r.u - 2 * cr : b <= 0 ? l.u - cl : fminf(l.u - cl, r.u - cr);  // the fastest waves to both sides
		const float last = b <= 0 ? l.u + 2 * cl : a <= 0 ? r.u + cr : fmaxf(l.u + cl, r.u + cr);
		const float ql = a * l.u, qr = b * r.u, pl = ql * l.u + G / 2 * a * a, pr = qr * r.u + G / 2 * b * b;
		float push;
		if (first >= 0) { f.mass = ql; push = pl; }
		else if (last <= 0) { f.mass = qr; push = pr; }
		else
		{
			f.mass = (last * ql - first * qr + first * last * (b - a)) / (last - first);
			push = (last * pl - first * pr + first * last * (qr - ql)) / (last - first);
		}
		f.left = f.right = push;
		f.along = f.mass * (f.mass > 0 ? l.v : r.v);
	}
	f.left += G / 2 * (l.h + a) * (z - l.z);
	f.right += G / 2 * (r.h + b) * (z - r.z);
	return f;
}
smartAnywhere Side sideOf(float4 c, bool down)
{
	Side s = {c.x, 0, 0, c.w};
	if (c.x > DRY) { s.u = (down ? c.z : c.y) / c.x; s.v = (down ? c.y : c.z) / c.x; }
	return s;
}
// how quickly can waves cross this cell?
smartAnywhere float waveSpeed(float4 c, Cell cell)
{
	if (c.x <= DRY) return 0;
	const float wave = sqrtf(G * c.x);
	return (fabsf(c.y / c.x) + wave) / cell.w + (fabsf(c.z / c.x) + wave) / cell.h;
}
// asks before it changes, so that most threads do not have to wait for each other
static KEEP void keepLargest(int &largest, float v) { const int bits = bitsOf(v); if (bits > largest) atomicMax(&largest, bits); }

// the length of a step depends on the fastest wave of the whole map. each step measures it for the next one,
// so the numbers never have to go to the CPU. speeds and clock have a place for this step, and for the next
smartCompute step(smartView<float4> now, smartView<float4, smartWrite> next, smartView<float2, smartWrite> record, smartView<int, smartWrite> speeds, smartView<double, smartWrite> clock, World world, int round)
{
	const smartSize i = smartX(), j = smartY(), w = now.sizeX(), h = now.sizeY();
	if (i >= w || j >= h) return;
	const double time = clock[round % 2];
	const float fastest = floatOf(speeds[round % 3]), left = (float)(world.end - time);
	float dt = fminf(fastest > 0.25f ? 0.5f / fastest : 2.0f, left); // no wave crosses more than half a cell
	if (dt < 0) dt = 0;
	if (i == 0 && j == 0) { clock[(round + 1) % 2] = dt == left ? world.end : time + dt; speeds[(round + 2) % 3] = 0; }

	const float4 c = now(i, j);
	const Side x = sideOf(c, false), y = sideOf(c, true);
	Side wall[4] = {x, x, y, y}; // outside of the map: the same water, or a wall
	if (!world.open) for (int k = 0; k < 4; k++) wall[k].u = -wall[k].u;
	else for (int k = 0; k < 4; k++) if (k % 2 == 0 ? wall[k].u > 0 : wall[k].u < 0) wall[k].h = 0; // nothing comes in
	const Flux l = flow(i > 0 ? sideOf(now(i - 1, j), false) : wall[0], x), r = flow(x, i < w - 1 ? sideOf(now(i + 1, j), false) : wall[1]);
	const Flux u = flow(j > 0 ? sideOf(now(i, j - 1), true) : wall[2], y), d = flow(y, j < h - 1 ? sideOf(now(i, j + 1), true) : wall[3]);

	const float tx = dt / world.cell.w, ty = dt / world.cell.h;
	float depth = c.x - tx * (r.mass - l.mass) - ty * (d.mass - u.mass) + world.rain * dt;
	const float sx = i - world.springX, sy = j - world.springY;
	if (sx * sx + sy * sy <= world.springSize * world.springSize) depth += world.inflow * dt;
	float qx = c.y - tx * (r.left - l.right) - ty * (d.along - u.along);
	float qy = c.z - ty * (d.left - u.right) - tx * (r.along - l.along);
	if (depth <= DRY) { qx = qy = 0; if (depth < 0) depth = 0; }
	else // friction, for the speed at the end of the step: it can stop the water, but never turn it around
	{
		const float drag = dt * G * world.roughness * world.roughness / (depth * depth * cbrtf(depth));
		const float slower = 2 / (1 + sqrtf(1 + 4 * drag * sqrtf(qx * qx + qy * qy)));
		qx *= slower; qy *= slower;
	}
	const float4 result = make_float4(depth, qx, qy, c.w);
	next(i, j) = result;
	const float speed = waveSpeed(result, world.cell);
	if (speed > 0) keepLargest(speeds[(round + 1) % 3], speed);

	float2 &r2 = record(i, j); // the largest depth so far, and when the water came
	if (depth > r2.x) r2.x = depth;
	if (r2.y == -1 && depth > 0.1f) r2.y = (float)time;
}
smartCompute measureSpeed(smartView<float4> now, smartView<int, smartWrite> speeds, Cell cell, int place)
{
	const smartSize i = smartX();
	if (i < now.size()) { const float speed = waveSpeed(now[i], cell); if (speed > 0) keepLargest(speeds[place], speed); }
}

struct Flood
{
	World world = {{1, 1}, 0.03f, 0, 0, 0, 0, -1, true, 1e30};
	smartMemory<float4> now, next;
	smartMemory<float2> record;
	smartMemory<int> speeds = smartOwn<int>(3);
	smartMemory<double> clock = smartOwn<double>(2);
	int round = 0;

	Flood(const smartMemory<float> &ground, Cell cell) : now(smartOwn<float4>(ground.sizeX(), ground.sizeY())), next(smartOwn<float4>(ground.sizeX(), ground.sizeY())),
		record(smartOwn<float2>(ground.sizeX(), ground.sizeY()))
	{
		world.cell = cell;
		build(ground);
	}
	void build(const smartMemory<float> &ground); // dry
	void restartClock();
	// after every change that is not a step: the next one has to know the fastest wave
	void changed()
	{
		speeds = {0, 0, 0};
		smartLaunch(measureSpeed, now.size(), now, speeds, world.cell, round % 3);
	}
	void run(int steps)
	{
		for (int k = 0; k < steps; k++)
		{
			smartLaunch(step, now.shape(), now, next, record, speeds, clock, world, round);
			swap(now, next);
			round++;
		}
	}
	double time() const { return clock.get(round % 2); }
	int runUntil(double end)
	{
		const int from = round;
		world.end = end;
		while (time() < end) run(50);
		world.end = 1e30;
		return round - from;
	}
};
smartCompute buildKernel(smartView<float> ground, smartView<float4, smartWrite> now)
{
	const smartSize i = smartX();
	if (i < now.size()) now[i] = make_float4(0, 0, 0, ground[i]);
}
smartCompute restartRecord(smartView<float4> now, smartView<float2, smartWrite> record)
{
	const smartSize i = smartX();
	if (i < now.size()) record[i] = make_float2(now[i].x, now[i].x > 0.1f ? -2.0f : -1.0f); // -2: it was wet from the start
}
void Flood::build(const smartMemory<float> &ground) { smartLaunch(buildKernel, now.size(), ground, now); restartClock(); }
void Flood::restartClock() { clock = {0, 0}; smartLaunch(restartRecord, now.size(), now, record); changed(); }

// ---- is it right?

// the exact depth after a dam breaks: Stoker (1957), or Ritter (1892) if the ground behind it is dry
static double exactDam(double hl, double hr, double x, double t)
{
	const double cl = sqrt(9.81 * hl), s = x / t;
	if (hr <= 0) return s < -cl ? hl : s > 2 * cl ? 0 : (2 * cl - s) * (2 * cl - s) / (9 * 9.81);
	double low = hr, high = hl; // the depth in the middle: the speed behind the falling and behind the rising wave must be the same
	for (int k = 0; k < 100; k++)
	{
		const double m = (low + high) / 2, falling = 2 * (cl - sqrt(9.81 * m)), rising = (m - hr) * sqrt(9.81 / 2 * (m + hr) / (m * hr));
		if (falling > rising) low = m; else high = m;
	}
	const double m = (low + high) / 2, u = 2 * (cl - sqrt(9.81 * m)), front = m * u / (m - hr);
	return s < -cl ? hl : s < u - sqrt(9.81 * m) ? (2 * cl - s) * (2 * cl - s) / (9 * 9.81) : s < front ? m : hr;
}
static double damError(int n, double hl, double hr, bool down)
{
	const double length = 2000, t = 50, dx = length / n;
	auto ground = down ? smartOwn<float>(4, n) : smartOwn<float>(n, 4);
	Flood flood(ground, {(float)dx, (float)dx});
	flood.world.open = false;
	flood.world.roughness = 0;
	std::vector<float4> v((size_t)n * 4);
	for (int k = 0; k < 4 * n; k++) { const int i = down ? k / 4 : k % n; v[k] = make_float4((float)(i < n / 2 ? hl : hr), 0, 0, 0); }
	flood.now = v;
	flood.changed();
	flood.runUntil(t);
	v = flood.now.toVector();
	double error = 0, all = 0;
	for (int i = 0; i < n; i++)
	{
		const double exact = exactDam(hl, hr, (i + 0.5) * dx - length / 2, t);
		error += fabs(v[down ? 4 * i : i].x - exact);
		all += exact;
	}
	return error / all;
}
static double waterIn(const std::vector<float4> &v) { double sum = 0; for (const float4 &c : v) sum += c.x; return sum; }

static int check()
{
#ifdef SMART_CUDA
	const int w = 300, h = 200, many = 5000, finest = 400, n = 500;
#else
	const int w = 120, h = 80, many = 600, finest = 100, n = 250; // the same with less work
#endif
	int wrong = 0;
	auto result = [&](bool good, const char *text) { printf("%s  %s\n", good ? "good " : "WRONG", text); if (!good) wrong++; };
	char text[300];
	for (int kind = 0; kind < 2; kind++)
	{
		const double hr = kind == 0 ? 2 : 0, coarse = damError(n, 10, hr, false), fine = damError(4 * n, 10, hr, false), turned = damError(n, 10, hr, true);
		snprintf(text, sizeof(text), "dam break onto %s ground, compared with the exact solution: %.2f %% off with %d cells, %.2f %% with %d", kind == 0 ? "wet" : "dry", 100 * coarse, n, 100 * fine, 4 * n);
		result(coarse < 0.02 && fine < 0.5 * coarse && fabs(turned - coarse) < 1e-5, text);
	}
	{
		auto land = makeLand(w, h, 5);
		Flood flood(land, {5, 5});
		flood.world.open = false;
		std::vector<float4> v = flood.now.toVector();
		const float level = (float)smartMeasure(land).mean;
		for (float4 &c : v) c.x = c.w < level ? level - c.w : 0;
		const std::vector<float4> before = v;
		flood.now = v;
		flood.changed();
		flood.run(many);
		v = flood.now.toVector();
		double fastest = 0, moved = 0;
		for (size_t k = 0; k < v.size(); k++)
		{
			if (v[k].x > 0.01f) fastest = std::max(fastest, sqrt((double)v[k].y * v[k].y + v[k].z * v[k].z) / v[k].x);
			moved = std::max(moved, (double)fabsf(v[k].x - before[k].x));
		}
		snprintf(text, sizeof(text), "a lake between hills stays at rest: fastest %.1g mm/s, moved %.1g mm in %d steps", 1000 * fastest, 1000 * moved, many);
		result(fastest < 0.005 && moved < 0.005, text);
	}
	{
		auto land = makeLand(w, h, 5);
		Flood flood(land, {5, 5});
		flood.world.open = false;
		std::vector<float4> v = flood.now.toVector();
		for (int j = h / 3; j < h * 2 / 3; j++) for (int i = w / 3; i < w * 2 / 3; i++) v[i + w * j].x = 30;
		const double before = waterIn(v);
		flood.now = v;
		flood.changed();
		flood.run(many);
		v = flood.now.toVector();
		float lowest = 1;
		for (const float4 &c : v) lowest = std::min(lowest, c.x);
		snprintf(text, sizeof(text), "a wave between hills loses no water: %.1g %% different after %d steps, %.0f s", 100 * fabs(waterIn(v) / before - 1), many, flood.time());
		result(fabs(waterIn(v) / before - 1) < 1e-4 && lowest >= 0, text);
	}
	for (int cells = 100; cells <= finest; cells *= 4) // rain on a slope, until as much runs off as falls. Manning: speed = depth^(2/3) sqrt(slope) / n
	{
		const double length = 400, slope = 0.05, n = 0.03, rain = 50 / 3.6e6, dx = length / cells;
		std::vector<float> v((size_t)cells * 4);
		for (int k = 0; k < 4 * cells; k++) v[k] = (float)(100 - slope * dx * (k % cells));
		auto ground = smartOwn<float>(cells, 4);
		ground = v;
		Flood flood(ground, {(float)dx, (float)dx});
		flood.world.roughness = (float)n;
		flood.world.rain = (float)rain;
		flood.runUntil(3600);
		const std::vector<float4> end = flood.now.toVector();
		double error = 0, all = 0;
		for (int i = 0; i < cells; i++)
		{
			const double exact = pow(rain * (i + 0.5) * dx * n / sqrt(slope), 0.6);
			error += fabs(end[i + cells].x - exact);
			all += exact;
		}
		const double leaves = end[2 * cells - 2].y / (rain * (length - 1.5 * dx));
		snprintf(text, sizeof(text), "rain on a slope, compared with Manning: depth %.1f %% off with cells of %g m, %.2f %% of the rain runs off", 100 * error / all, dx, 100 * leaves);
		result(error / all < 0.1 && fabs(leaves - 1) < 0.02, text);
	}
	return wrong;
}

// ---- changing the land

// water in every hollow, up to where it runs over: the height of the lowest way out
smartCompute fillOnce(smartView<float4> now, smartView<float> water, smartView<float, smartWrite> next, smartView<int, smartWrite> changed)
{
	const smartSize i = smartX(), j = smartY(), w = now.sizeX(), h = now.sizeY();
	if (i >= w || j >= h) return;
	const float before = water(i, j);
	float lowest = before;
	if (i > 0 && j > 0 && i < w - 1 && j < h - 1) lowest = fminf(fminf(lowest, fminf(water(i - 1, j), water(i + 1, j))), fminf(water(i, j - 1), water(i, j + 1)));
	next(i, j) = fmaxf(now(i, j).w, lowest);
	if (next(i, j) != before) changed[0] = 1;
}
static void fillLakes(Flood &flood)
{
	const smartSize w = flood.now.sizeX(), h = flood.now.sizeY();
	auto water = smartOwn<float>(w, h), next = smartOwn<float>(w, h);
	auto changed = smartOwn<int>(1);
	auto &now = flood.now;
	smartFor2D(i, j, w, h, now, water) { water(i, j) = i == 0 || j == 0 || i == now.sizeX() - 1 || j == now.sizeY() - 1 ? now(i, j).w : 1e9f; };
	do
		for (int round = 0; round < 64; round++)
		{
			if (round == 63) changed = {0};
			smartLaunch(fillOnce, now.shape(), now, water, next, changed);
			swap(water, next);
		}
	while (changed.get(0) != 0);
	smartFor2D(i, j, w, h, now, water) { const float depth = water(i, j) - now(i, j).w; if (depth > now(i, j).x) now(i, j) = make_float4(depth, 0, 0, now(i, j).w); };
	flood.restartClock();
}
// a wall from one place to another, in cells. its top is as high as "level". or a canal, if it digs
static void buildWall(Flood &flood, float x0, float y0, float x1, float y1, float level, float thick, bool dig)
{
	auto &now = flood.now;
	smartFor2D(i, j, now.sizeX(), now.sizeY(), now)
	{
		const float dx = x1 - x0, dy = y1 - y0, length = dx * dx + dy * dy;
		float t = length > 0 ? ((i - x0) * dx + (j - y0) * dy) / length : 0;
		t = fminf(fmaxf(t, 0), 1);
		const float ax = i - x0 - t * dx, ay = j - y0 - t * dy, away = sqrtf(ax * ax + ay * ay) - thick;
		if (away > 2) return;
		float4 c = now(i, j);
		const float top = away <= 0 ? level : level + (dig ? 1 : -1) * away * 10; // a slope at the sides
		if (dig ? top >= c.w : top <= c.w) return;
		if (!dig) c.x = fmaxf(0, c.x - (top - c.w)); // a wall in the water pushes it away
		c.w = top;
		if (c.x <= DRY) c.y = c.z = 0;
		now(i, j) = c;
	};
	flood.changed();
}
// all walls and canals are gone. the water stays where it is, and falls down
static void breakWalls(Flood &flood, const smartMemory<float> &natural)
{
	auto &now = flood.now;
	smartFor2D(i, j, now.sizeX(), now.sizeY(), now, natural)
	{
		float4 c = now(i, j);
		c.x = fmaxf(0, c.x - fmaxf(0, natural(i, j) - c.w));
		c.w = natural(i, j);
		now(i, j) = c;
	};
	flood.restartClock();
}

// ---- the picture: one ray for each pixel, until it hits the ground or the water

struct Eye
{
	float x, y, z, yaw, pitch;   // meters. yaw 0 looks up the map, to the north
	float tall;                  // heights are drawn this many times as high
	float high, lateColor, time; // the highest ground, the arrival time with the last color, and the clock for the ripples
	int show;                    // 0 water, 1 depth, 2 speed, 3 the largest depth, 4 when the water came
	int pickX, pickY;            // the pixel of the mouse
	bool valley;                 // the made-up one, with houses
};
smartAnywhere float3 add(float3 a, float3 b, float k = 1) { return make_float3(a.x + k * b.x, a.y + k * b.y, a.z + k * b.z); }
smartAnywhere float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
smartAnywhere float3 unit(float3 a) { const float k = 1 / sqrtf(dot(a, a) + 1e-20f); return make_float3(a.x * k, a.y * k, a.z * k); }
smartAnywhere float3 mix(float3 a, float3 b, float t) { t = fminf(fmaxf(t, 0), 1); return make_float3(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.z + t * (b.z - a.z)); }
smartAnywhere float3 rainbow(float t) // blue, green, yellow, red
{
	t = fminf(fmaxf(t, 0), 1) * 3;
	const float3 c[4] = {make_float3(0.12f, 0.25f, 0.75f), make_float3(0.10f, 0.70f, 0.55f), make_float3(0.98f, 0.85f, 0.20f), make_float3(0.85f, 0.10f, 0.12f)};
	return t < 1 ? mix(c[0], c[1], t) : t < 2 ? mix(c[1], c[2], t - 1) : mix(c[2], c[3], t - 2);
}

struct Place { float ground, water, speedX, speedY; }; // heights as drawn. water is below the ground where it is dry
smartAnywhere Place placeAt(const smartView<float4> &now, float x, float y, Cell cell, float tall)
{
	const smartSize w = now.sizeX(), h = now.sizeY();
	const float u = fminf(fmaxf(x / cell.w, 0), w - 1.001f), v = fminf(fmaxf(y / cell.h, 0), h - 1.001f);
	const smartSize i = (smartSize)u, j = (smartSize)v;
	const float s = u - i, t = v - j;
	const float4 c[4] = {now(i, j), now(i + 1, j), now(i, j + 1), now(i + 1, j + 1)};
	const float weight[4] = {(1 - s) * (1 - t), s * (1 - t), (1 - s) * t, s * t};
	Place p = {0, 0, 0, 0};
	float wet = 0;
	for (int k = 0; k < 4; k++)
	{
		p.ground += weight[k] * c[k].w;
		if (c[k].x < 0.03f) continue; // only wet cells know how high the water is, so that a shore is a clean line
		wet += weight[k];
		p.water += weight[k] * (c[k].x + c[k].w);
		p.speedX += weight[k] * c[k].y / c[k].x;
		p.speedY += weight[k] * c[k].z / c[k].x;
	}
	p.ground *= tall;
	if (wet > 0) { p.water *= tall / wet; p.speedX /= wet; p.speedY /= wet; }
	else p.water = p.ground - 1;
	return p;
}
smartAnywhere float3 skyColor(float3 d) { return mix(make_float3(0.60f, 0.70f, 0.78f), make_float3(0.07f, 0.20f, 0.48f), 2.2f * d.z); }

smartCompute draw(smartView<float4> now, smartView<float> natural, smartView<float2> record, smartView<uchar4, smartWrite> picture, smartView<float, smartWrite> picked, Eye eye, Cell cell)
{
	const smartSize px = smartX(), py = smartY(), w = picture.sizeX(), h = picture.sizeY();
	if (px >= w || py >= h) return;
	const float wide = cell.w * (now.sizeX() - 1), long_ = cell.h * (now.sizeY() - 1), small = fminf(cell.w, cell.h);
	const float3 ahead = make_float3(sinf(eye.yaw) * cosf(eye.pitch), -cosf(eye.yaw) * cosf(eye.pitch), sinf(eye.pitch)), right = make_float3(cosf(eye.yaw), sinf(eye.yaw), 0);
	const float3 up = make_float3(ahead.y * right.z - ahead.z * right.y, ahead.z * right.x - ahead.x * right.z, ahead.x * right.y - ahead.y * right.x);
	const float sx = (2 * (px + 0.5f) - w) / h * 0.6f, sy = (h - 2 * (py + 0.5f)) / h * 0.6f;
	const float3 from = make_float3(eye.x, eye.y, eye.z), d = unit(add(add(ahead, right, sx), up, sy)), sun = unit(make_float3(-0.45f, 0.62f, 0.45f));
	float3 color = skyColor(d);

	// the part of the ray above the map
	float t0 = 0, t1 = 1e9f;
	const float low[3] = {0, 0, -1e6f}, high[3] = {wide, long_, eye.high * eye.tall + 1}, o[3] = {from.x, from.y, from.z}, dir[3] = {d.x, d.y, d.z};
	for (int k = 0; k < 3; k++)
	{
		const float s = fabsf(dir[k]) < 1e-9f ? 1e-9f : dir[k], a = (low[k] - o[k]) / s, b = (high[k] - o[k]) / s;
		t0 = fmaxf(t0, fminf(a, b)); t1 = fminf(t1, fmaxf(a, b));
	}
	bool hit = false, cut = false;
	float t = t0, before = t0;
	if (t0 < t1)
		for (int k = 0; k < 700 && t <= t1; k++)
		{
			const float3 at = add(from, d, t);
			const Place p = placeAt(now, at.x, at.y, cell, eye.tall);
			const float above = at.z - fmaxf(p.ground, p.water);
			if (above < 0) { hit = true; cut = k == 0 && t0 > 0; break; }
			before = t;
			t += fmaxf(0.4f * above, 0.5f * small + 0.0008f * t); // far away, the steps can be longer
		}
	if (hit && !cut)
		for (int k = 0; k < 8; k++)
		{
			const float middle = (before + t) / 2;
			const float3 at = add(from, d, middle);
			const Place p = placeAt(now, at.x, at.y, cell, eye.tall);
			if (at.z < fmaxf(p.ground, p.water)) t = middle; else before = middle;
		}
	if (px == eye.pickX && py == eye.pickY)
	{
		const float3 at = add(from, d, t);
		picked[0] = hit && !cut ? at.x / cell.w : -1;
		picked[1] = hit && !cut ? at.y / cell.h : -1;
	}
	if (hit)
	{
		const float3 at = add(from, d, t);
		const Place p = placeAt(now, at.x, at.y, cell, eye.tall);
		const float depth = (p.water - p.ground) / eye.tall;
		if (cut) color = at.z > p.ground ? make_float3(0.03f, 0.09f, 0.14f) : mix(make_float3(0.09f, 0.065f, 0.045f), make_float3(0.16f, 0.12f, 0.08f), fabsf(sinf(at.z * 0.02f / eye.tall * 6)));
		else
		{
			const float e = fmaxf(small, 0.0012f * t);
			const Place l = placeAt(now, at.x - e, at.y, cell, eye.tall), r = placeAt(now, at.x + e, at.y, cell, eye.tall), u = placeAt(now, at.x, at.y - e, cell, eye.tall), b = placeAt(now, at.x, at.y + e, cell, eye.tall);
			const float3 n = unit(make_float3(l.ground - r.ground, u.ground - b.ground, 2 * e));
			float lit = fmaxf(0, dot(n, sun));
			float s = 2 * small;
			for (int k = 0; k < 60 && lit > 0; k++) // is there a hill between here and the sun?
			{
				const float3 q = add(make_float3(at.x, at.y, fmaxf(p.ground, p.water) + 0.3f), sun, s);
				if (q.x < 0 || q.y < 0 || q.x > wide || q.y > long_ || q.z > eye.high * eye.tall) break;
				const float above = q.z - placeAt(now, q.x, q.y, cell, eye.tall).ground;
				if (above < 0) lit = 0;
				s += fmaxf(small, 0.5f * above);
			}
			const float grain = 0.88f + 0.24f * smoothRandom(at.x / small * 0.7f, at.y / small * 0.7f, 3) * smoothRandom(at.x / small * 0.09f, at.y / small * 0.09f, 4) * 2;
			const float height = p.ground / (eye.high * eye.tall), steep = 1 - unit(make_float3(n.x / eye.tall, n.y / eye.tall, n.z)).z;
			float3 ground = mix(make_float3(0.12f, 0.19f, 0.055f), make_float3(0.30f, 0.25f, 0.13f), height * 1.6f);
			ground = mix(ground, make_float3(0.25f, 0.20f, 0.155f), (steep - 0.10f) * 6);
			const smartSize i = (smartSize)(at.x / cell.w + 0.5f), j = (smartSize)(at.y / cell.h + 0.5f);
			const float2 past = record(i, j);
			const float built = now(i, j).w - natural(i, j);
			if (eye.valley && houseAt(i * cell.w, j * cell.h) > 0) ground = steep > 0.25f ? make_float3(0.60f, 0.55f, 0.46f) : make_float3(0.42f, 0.13f, 0.07f);
			if (built > 0.5f) ground = make_float3(0.42f, 0.42f, 0.41f); // a dam
			if (past.y >= 0 && eye.show == 0) ground = mix(ground, make_float3(0.13f, 0.095f, 0.055f), 0.75f); // mud where the flood was
			if (eye.show == 3 && past.x > 0.05f) ground = mix(ground, rainbow(past.x / 15), 0.8f);
			if (eye.show == 4 && past.y >= 0) ground = mix(ground, rainbow(1 - past.y / eye.lateColor), 0.8f);
			const float light = grain * (0.26f + 1.05f * lit);
			color = make_float3(ground.x * light, ground.y * light, ground.z * light);
			if (depth > 0 && eye.show < 3)
			{
				const float speed = sqrtf(p.speedX * p.speedX + p.speedY * p.speedY);
				float3 water = mix(make_float3(0.13f, 0.17f, 0.15f), make_float3(0.02f, 0.075f, 0.12f), depth / 25);
				if (eye.show == 1) water = rainbow(depth / 15);
				if (eye.show == 2) water = rainbow(speed / 15);
				const float ripple = 0.10f / (1 + t / (150 * small)), k = 1 / (1.5f * small); // small waves that move with the water
				const float a = smoothRandom((at.x - p.speedX * eye.time * 0.2f) * k, (at.y - p.speedY * eye.time * 0.2f) * k + eye.time * 0.5f, 11) - 0.5f;
				const float c = smoothRandom((at.x - p.speedX * eye.time * 0.2f) * k + eye.time * 0.6f, (at.y - p.speedY * eye.time * 0.2f) * k, 12) - 0.5f;
				const bool shore = l.water < l.ground || r.water < r.ground || u.water < u.ground || b.water < b.ground;
				const float3 m = unit(make_float3((shore ? 0 : l.water - r.water) / (2 * e) + ripple * a, (shore ? 0 : u.water - b.water) / (2 * e) + ripple * c, 1));
				const float facing = fmaxf(0, -dot(m, d)), mirror = 0.03f + 0.97f * powf(1 - facing, 5);
				const float3 back = add(d, m, 2 * facing);
				const float shine = powf(fmaxf(0, dot(unit(back), sun)), 120) * (lit > 0 ? 1.0f : 0.0f);
				color = mix(color, make_float3(water.x * (0.5f + 0.6f * lit), water.y * (0.5f + 0.6f * lit), water.z * (0.5f + 0.6f * lit)), eye.show > 0 ? 0.9f : 1 - 0.8f * expf(-depth / 1.2f));
				if (eye.show == 0)
				{
					const float foam = (speed - 5) / 14 * (0.5f + smoothRandom((at.x - p.speedX * eye.time * 0.2f) * k * 1.7f, (at.y - p.speedY * eye.time * 0.2f) * k * 1.7f, 13));
					color = mix(color, make_float3(0.62f, 0.62f, 0.57f), fminf(foam, 0.75f));
					color = mix(color, skyColor(make_float3(back.x, back.y, fabsf(back.z))), mirror * 0.8f);
					color = add(color, make_float3(1, 0.95f, 0.8f), 0.7f * shine);
				}
			}
			color = mix(color, make_float3(0.58f, 0.68f, 0.76f), 0.6f * (1 - expf(-t / (5 * fmaxf(wide, long_))))); // haze
		}
	}
	picture(px, py) = make_uchar4((unsigned char)(255 * fminf(sqrtf(color.x), 1)), (unsigned char)(255 * fminf(sqrtf(color.y), 1)), (unsigned char)(255 * fminf(sqrtf(color.z), 1)), 255);
}

// ---- the program

struct Scene
{
	Cell cell;
	smartMemory<float> natural;
	std::unique_ptr<Flood> flood;
	Eye eye = {};
	float wide = 0;

	Scene(const char *path, int w, int h) { make(path, w, h); }
	void make(const char *path, int w, int h)
	{
		if (path != NULL)
		{
			natural = readLand(path, w, cell);
			const float lowest = (float)smartMeasure(natural).low; // small numbers are more exact
			smartFor(i, natural.size(), natural) { natural[i] -= lowest; };
		}
		else
		{
			cell = {5000.0f / w, 3000.0f / h};
			natural = makeValley(w, h, cell);
		}
		flood.reset(new Flood(natural, cell));
		wide = cell.w * natural.sizeX();
		eye.high = (float)smartMeasure(natural).high + 5;
		eye.pickX = -1;
		if (path != NULL)
		{
			eye.tall = 2;
			eye.x = wide / 2; eye.y = cell.h * natural.sizeY() * 1.05f; eye.z = eye.high * eye.tall + wide * 0.2f;
			eye.pitch = -0.55f;
			eye.lateColor = 3600;
		}
		else
		{
			eye.tall = 1;
			eye.x = 4250; eye.y = 2180; eye.z = 330; eye.yaw = -1.30f; eye.pitch = -0.17f;
			eye.valley = true;
			eye.lateColor = 300;
			dam();
		}
	}
	void dam() // of the made-up valley, with its lake
	{
		const float x = DAM / cell.w, y = riverAt(DAM) / cell.h, reach = 420 / cell.h;
		buildWall(*flood, x, y - reach, x, y + reach, CREST, 12 / cell.w, false);
		fillLakes(*flood);
		auto &now = flood->now;
		smartFor(i, now.size(), now) { now[i].x = fminf(now[i].x, fmaxf(0, CREST - 3 - now[i].w)); };
		flood->restartClock();
	}
};

int main(int argc, char **argv)
try
{
	const std::string what = argc > 1 ? argv[1] : "";
	if (what == "check") return check();
#ifdef SMART_CUDA
	const int w = 1600, h = 960;
#else
	const int w = 250, h = 150;
#endif
	auto picked = smartOwn<float>(2);
	if (what == "picture")
	{
		Scene scene(argc > 4 ? argv[4] : NULL, w, h);
		Flood &flood = *scene.flood;
		breakWalls(flood, scene.natural);
		smartWait();
		const auto start = std::chrono::steady_clock::now();
		const int steps = flood.runUntil(argc > 3 ? atof(argv[3]) : 120);
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
		printf("%d steps, %.3f ms for each, %lld cells\n", steps, ms / std::max(steps, 1), (long long)flood.now.size());
		auto picture = smartOwn<uchar4>(1280, 720);
		scene.eye.time = (float)flood.time();
		const std::string path = argc > 2 ? argv[2] : "flood.png";
		for (int show = 0; show < 5; show++)
		{
			scene.eye.show = show;
			smartLaunch(draw, picture.shape(), flood.now, scene.natural, flood.record, picture, picked, scene.eye, scene.cell);
			smartSave(picture, (path.substr(0, path.rfind('.')) + (show > 0 ? "_" + std::to_string(show) : "") + ".png").c_str());
		}
		return 0;
	}

	Scene scene(argc > 1 ? argv[1] : NULL, argc > 1 ? 1201 : w, h);
	Flood &flood = *scene.flood;
	Eye &eye = scene.eye;
	const Eye home = eye;
	printf("W A S D fly, Q E down and up, shift faster. hold the left mouse button to look around\n"
		"right mouse button   from one hillside to the other: builds a dam, as high as the place where you begin\n"
		"G   the right button digs a canal instead\n"
		"F   fills all lakes, up to where they run over\n"
		"X   breaks all dams!\n"
		"R   heavy rain, 100 mm in an hour        O   a river of 2000 cubic meters per second starts under the mouse\n"
		"1 water   2 depth   3 speed   4 the largest depth   5 when the water came\n"
		"space pauses   , and . slower and faster   V draws heights 1, 2 or 4 times as high   C starts again   Escape closes\n");
	const int pw = 1280, ph = 720;
	smartWindow window(pw, ph, "Smart CUDA flood");
	auto picture = smartOwn<uchar4>(pw, ph);
	int steps = argc > 1 ? 16 : 4;
	bool paused = false, dig = false, building = false, looking = false;
	float level = 0, lastX = 0, lastY = 0, pace = 0;
	smartSize lookX = 0, lookY = 0;
	auto last = std::chrono::steady_clock::now();
	double lastTime = 0;
	while (window.isOpen())
	{
		const auto moment = std::chrono::steady_clock::now();
		const float seconds = std::min(0.1f, std::chrono::duration<float>(moment - last).count());
		last = moment;

		// flying
		const float go = seconds * scene.wide * 0.09f * (window.held(GLFW_KEY_LEFT_SHIFT) ? 4 : 1);
		const float forward = (float)(window.held('W') - window.held('S')), aside = (float)(window.held('D') - window.held('A')), rise = (float)(window.held('E') - window.held('Q'));
		eye.x += go * (forward * sinf(eye.yaw) * cosf(eye.pitch) + aside * cosf(eye.yaw));
		eye.y += go * (-forward * cosf(eye.yaw) * cosf(eye.pitch) + aside * sinf(eye.yaw));
		eye.z += go * (forward * sinf(eye.pitch) + rise);
		smartSize i, j;
		const bool look = window.mouse(i, j);
		if (look && looking) { eye.yaw -= (i - lookX) * 0.0025f; eye.pitch = std::min(1.5f, std::max(-1.5f, eye.pitch + (j - lookY) * 0.0025f)); }
		looking = look; lookX = i; lookY = j;
		const float mx = eye.x / scene.cell.w, my = eye.y / scene.cell.h;
		if (mx >= 0 && my >= 0 && mx < flood.now.sizeX() && my < flood.now.sizeY()) // not under the ground
		{
			const float4 c = flood.now.get((smartSize)mx, (smartSize)my);
			eye.z = std::max(eye.z, (c.w + c.x) * eye.tall + 3 * scene.cell.w);
		}

		// changing the land. the picture before this one knows what is under the mouse
		eye.pickX = eye.pickY = -1;
		if (window.mouse(i, j, -1)) { eye.pickX = (int)i; eye.pickY = (int)j; }
		const std::vector<float> under = picked.toVector();
		const bool onLand = eye.pickX >= 0 && under[0] >= 0;
		if (window.mouse(i, j, GLFW_MOUSE_BUTTON_RIGHT) && onLand)
		{
			if (!building) { level = flood.now.get((smartSize)under[0], (smartSize)under[1]).w; lastX = under[0]; lastY = under[1]; }
			buildWall(flood, lastX, lastY, under[0], under[1], level, 2, dig);
			lastX = under[0]; lastY = under[1];
			building = true;
		}
		else if (!window.mouse(i, j, GLFW_MOUSE_BUTTON_RIGHT)) building = false;
		if (window.pressed('G')) dig = !dig;
		if (window.pressed('F')) fillLakes(flood);
		if (window.pressed('X')) { breakWalls(flood, scene.natural); lastTime = 0; }
		if (window.pressed('R')) flood.world.rain = flood.world.rain > 0 ? 0 : 0.1f / 3600;
		if (window.pressed('O'))
		{
			World &world = flood.world;
			if (world.inflow > 0 || !onLand) world.inflow = 0;
			else
			{
				world.springX = under[0]; world.springY = under[1]; world.springSize = 4;
				world.inflow = 2000 / (49 * scene.cell.w * scene.cell.h); // the disk has 49 cells
			}
		}
		if (window.pressed('C')) { flood.build(scene.natural); if (argc < 2) scene.dam(); flood.world.rain = flood.world.inflow = 0; eye = home; lastTime = 0; }
		if (window.pressed('V')) { eye.z /= eye.tall; eye.tall = eye.tall < 4 ? 2 * eye.tall : 1; eye.z *= eye.tall; }
		for (int k = 0; k < 5; k++) if (window.pressed('1' + k)) eye.show = k;
		if (window.pressed(GLFW_KEY_SPACE)) paused = !paused;
		if (window.pressed(GLFW_KEY_COMMA)) steps = std::max(1, steps / 2);
		if (window.pressed(GLFW_KEY_PERIOD)) steps = std::min(256, steps * 2);

		if (!paused) flood.run(steps);
		eye.time = (float)flood.time();
		if (eye.show == 4 && argc > 1) eye.lateColor = std::max(60.0f, eye.time);
		smartLaunch(draw, picture.shape(), flood.now, scene.natural, flood.record, picture, picked, eye, scene.cell);
		pace += 0.05f * ((float)(eye.time - lastTime) / std::max(seconds, 1e-3f) - pace);
		lastTime = eye.time;
		const char *names[] = {"water", "depth, 0 to 15 m", "speed, 0 to 15 m/s", "largest depth, 0 to 15 m", "when the water came: red first"};
		char text[300], place[100] = "";
		if (onLand)
		{
			const float4 c = flood.now.get((smartSize)under[0], (smartSize)under[1]);
			snprintf(place, sizeof(place), "\nhere %.1f m deep, %.1f m/s", c.x, c.x > 0.01f ? sqrtf(c.y * c.y + c.z * c.z) / c.x : 0.0f);
		}
		snprintf(text, sizeof(text), "%d:%02d:%02d  %.0f x real time%s\n%s%s%s%s%s", (int)eye.time / 3600, (int)eye.time / 60 % 60, (int)eye.time % 60, pace, paused ? "  paused" : "",
			names[eye.show], flood.world.rain > 0 ? "  rain" : "", flood.world.inflow > 0 ? "  river" : "", dig ? "  dig" : "", place);
		window.label(text);
		window.show(picture);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
