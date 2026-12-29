// From terrain to rivers, as a pipeline with branches: where does the rain go?
//
//     riversExample                    live, on a terrain that is made up. the keys are printed when it starts
//     riversExample N36W113.hgt        a real one: any file of the SRTM elevation data
//     riversExample N36W113.hgt out    without a window: saves the map and all layers to the folder out
//     riversExample check              compares the results with a slow and simple version on the CPU
//
//     elevation --+-- shade ------------------------------+
//                 +-- filled --+-- lakes -----------------+-- map
//                 |            +-- direction --+-- catchments
//     rain -------|----------------------------+-- water -- rivers
#include "smartCuda_lib/smartCuda_window.h"
#include <algorithm>
#include <queue>
#include <string>

typedef smartMemory<float> Numbers;
typedef smartMemory<int> Places;

struct Cell { float w, h; }; // the size of a cell in meters

// the eight neighbours
smartAnywhere int stepX(int d) { return d == 0 || d == 1 || d == 7 ? 1 : d == 2 || d == 6 ? 0 : -1; }
smartAnywhere int stepY(int d) { return d >= 1 && d <= 3 ? 1 : d == 0 || d == 4 ? 0 : -1; }
smartAnywhere bool atEdge(smartSize i, smartSize j, smartSize w, smartSize h) { return i == 0 || j == 0 || i == w - 1 || j == h - 1; }

// ---- the stages

// light from the upper left
smartCompute shade(smartView<float> land, smartView<float, smartWrite> out, Cell cell)
{
	const smartSize i = smartX(), j = smartY(), w = out.sizeX(), h = out.sizeY();
	if (i >= w || j >= h) return;
	const smartSize l = i > 0 ? i - 1 : i, r = i < w - 1 ? i + 1 : i, u = j > 0 ? j - 1 : j, d = j < h - 1 ? j + 1 : j;
	const float dx = 3 * (land(r, j) - land(l, j)) / ((r - l) * cell.w), dy = 3 * (land(i, d) - land(i, u)) / ((d - u) * cell.h); // 3 times as steep looks better
	const float light = (dx * 0.5f + dy * 0.5f + 0.7f) / sqrtf(dx * dx + dy * dy + 1);
	out(i, j) = light < 0 ? 0 : light;
}

// water in a hollow rises until it finds a way out: every cell gets the height of the lowest way to the edge.
// each step up to the next cell adds a little, so that water on a lake also knows where to go
const float LITTLE = 1 / 1024.0f;
smartCompute fillOnce(smartView<float> land, smartView<float> water, smartView<float, smartWrite> next, smartView<int, smartWrite> changed)
{
	const smartSize i = smartX(), j = smartY(), w = land.sizeX(), h = land.sizeY();
	if (i >= w || j >= h) return;
	const float now = water(i, j);
	float lowest = now;
	if (!atEdge(i, j, w, h))
		for (int d = 0; d < 8; d++) lowest = fminf(lowest, water(i + stepX(d), j + stepY(d)) + LITTLE);
	next(i, j) = fmaxf(land(i, j), lowest);
	if (next(i, j) != now) changed[0] = 1;
}
static void fill(const Numbers &land, Numbers &filled)
{
	const smartSize w = land.sizeX(), h = land.sizeY();
	auto next = smartOwn<float>(w, h);
	auto changed = smartOwn<int>(1);
	smartFor2D(i, j, w, h, land, filled) { filled(i, j) = atEdge(i, j, land.sizeX(), land.sizeY()) ? land(i, j) : 1e9f; };
	do
	{
		for (int round = 0; round < 64; round++) // asking after every round would be slow
		{
			if (round == 63) changed = {0};
			smartLaunch(fillOnce, land.shape(), land, filled, next, changed);
			swap(filled, next);
		}
	}
	while (changed.get(0) != 0);
}

smartCompute depth(smartView<float> filled, smartView<float> land, smartView<float, smartWrite> out)
{
	const smartSize i = smartX(), j = smartY();
	if (i < out.sizeX() && j < out.sizeY()) out(i, j) = filled(i, j) - land(i, j);
}

// water goes to the neighbour with the steepest way down. -1: it leaves the map
smartAnywhere int steepest(const float *land, smartSize i, smartSize j, smartSize w, smartSize h, Cell cell)
{
	if (atEdge(i, j, w, h)) return -1;
	int best = -1;
	float most = 0;
	for (int d = 0; d < 8; d++)
	{
		const float dx = stepX(d) * cell.w, dy = stepY(d) * cell.h;
		const float slope = (land[i + w * j] - land[i + stepX(d) + w * (j + stepY(d))]) / sqrtf(dx * dx + dy * dy);
		if (slope > most) { most = slope; best = d; }
	}
	return best;
}
smartCompute findDirection(smartView<float> filled, smartView<int, smartWrite> out, Cell cell)
{
	const smartSize i = smartX(), j = smartY();
	if (i < out.sizeX() && j < out.sizeY()) out(i, j) = steepest(filled.data(), i, j, out.sizeX(), out.sizeY(), cell);
}

// the position of the next cell downhill
static Places nextCells(const Places &direction)
{
	auto next = smartOwn<int>(direction.sizeX(), direction.sizeY());
	smartFor2D(i, j, direction.sizeX(), direction.sizeY(), direction, next)
	{
		const int d = direction(i, j);
		next(i, j) = d < 0 ? -1 : (int)(i + stepX(d) + next.sizeX() * (j + stepY(d)));
	};
	return next;
}

// the rain of all cells above. going down cell by cell would take as many rounds as the longest river has cells.
// here every cell sends its sum 1 cell down, then 2, 4, 8... so 20 rounds are enough for a million cells
smartCompute sendDown(smartView<float> sum, smartView<int> next, smartView<float, smartWrite> newSum, smartView<int, smartWrite> newNext, smartView<int, smartWrite> moving)
{
	const smartSize c = smartX();
	if (c >= sum.size() || next[c] < 0) return;
	atomicAdd(&newSum[next[c]], sum[c]);
	newNext[c] = next[next[c]];
	if (newNext[c] >= 0) moving[0] = 1;
}
static void collect(const Places &direction, const Numbers &rain, Numbers &water)
{
	auto next = nextCells(direction), newNext = smartOwn<int>(direction.sizeX(), direction.sizeY());
	auto newSum = smartOwn<float>(direction.sizeX(), direction.sizeY());
	auto moving = smartOwn<int>(1);
	water = rain;
	do
	{
		moving = {0};
		newSum = water;
		newNext = next;
		smartLaunch(sendDown, next.size(), water, next, newSum, newNext, moving);
		swap(water, newSum);
		swap(next, newNext);
	}
	while (moving.get(0) != 0);
}

// where does the water of each cell leave the map? in the same way: 1 cell further, then 2, 4, 8...
smartCompute lookFurther(smartView<int> end, smartView<int, smartWrite> newEnd, smartView<int, smartWrite> changed)
{
	const smartSize c = smartX();
	if (c >= end.size()) return;
	newEnd[c] = end[end[c]];
	if (newEnd[c] != end[c]) changed[0] = 1;
}
static void findEnds(const Places &direction, Places &end)
{
	auto next = nextCells(direction), newEnd = smartOwn<int>(direction.sizeX(), direction.sizeY());
	auto changed = smartOwn<int>(1);
	smartFor(c, end.size(), next, end) { end[c] = next[c] < 0 ? (int)c : next[c]; };
	do
	{
		changed = {0};
		smartLaunch(lookFurther, end.size(), end, newEnd, changed);
		swap(end, newEnd);
	}
	while (changed.get(0) != 0);
}

// 0: no river. 1: the largest
smartCompute findRivers(smartView<float> water, smartView<float, smartWrite> out, float smallest)
{
	const smartSize i = smartX(), j = smartY();
	if (i >= out.sizeX() || j >= out.sizeY()) return;
	const float size = logf(fmaxf(water(i, j), 1) / smallest) / logf(1000.0f);
	out(i, j) = size < 0 ? 0 : 0.3f + 0.7f * fminf(size, 1);
}

struct Settings { int catchments; float low, high; };

smartAnywhere float3 blend(float3 a, float3 b, float t) { return make_float3(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.z + t * (b.z - a.z)); }

// everything comes together
smartCompute drawMap(smartView<float> land, smartView<float> light, smartView<float> lakes, smartView<float> rivers, smartView<int> ends,
	smartView<uchar4, smartWrite> out, smartView<Settings> settings)
{
	const smartSize i = smartX(), j = smartY(), w = out.sizeX(), h = out.sizeY();
	if (i >= w || j >= h) return;
	const Settings &s = settings[0];
	const float t = fminf(fmaxf((land(i, j) - s.low) / (s.high - s.low + 1e-6f), 0), 1);
	const float3 green = make_float3(0.36f, 0.47f, 0.30f), sand = make_float3(0.80f, 0.70f, 0.50f), rock = make_float3(0.62f, 0.45f, 0.36f), snow = make_float3(0.95f, 0.94f, 0.92f);
	float3 color = t < 0.35f ? blend(green, sand, t / 0.35f) : t < 0.75f ? blend(sand, rock, (t - 0.35f) / 0.4f) : blend(rock, snow, (t - 0.75f) / 0.25f);
	if (s.catchments) // each has its own color, and a dark line around it
	{
		const unsigned int id = (unsigned int)ends(i, j) * 2654435761u;
		color = blend(color, make_float3((id >> 24) / 255.0f, (id >> 16 & 255) / 255.0f, (id >> 8 & 255) / 255.0f), 0.45f);
		if ((i + 1 < w && ends(i + 1, j) != ends(i, j)) || (j + 1 < h && ends(i, j + 1) != ends(i, j))) color = blend(color, make_float3(0, 0, 0), 0.4f);
	}
	const bool lake = lakes(i, j) > 1; // deeper than 1 m
	const float bright = 0.35f + 0.95f * light(i, j);
	color = make_float3(color.x * bright, color.y * bright, color.z * bright);
	if (lake) color = blend(color, make_float3(0.16f, 0.42f, 0.66f), fminf(0.6f + lakes(i, j) / 100, 0.95f));
	float river = rivers(i, j);
	for (int d = 0; d < 8; d++) // large rivers are wider
	{
		const smartSize x = i + stepX(d), y = j + stepY(d);
		if (x >= 0 && y >= 0 && x < w && y < h && rivers(x, y) > 0.65f) river = fmaxf(river, rivers(x, y) - 0.15f);
	}
	if (river > 0 && !lake) color = blend(color, make_float3(0.05f, 0.27f, 0.62f), fminf(0.35f + river, 1));
	out(i, j) = make_uchar4((unsigned char)(255 * fminf(color.x, 1)), (unsigned char)(255 * fminf(color.y, 1)), (unsigned char)(255 * fminf(color.z, 1)), 255);
}

// ---- the pipeline

struct Rivers
{
	smartPipeline<float> p;
	smartMemory<Settings> settings = smartOwn<Settings>(1); // memory as an argument can change between two runs
	smartLayer<float> rain, filled, lakes, water;
	smartLayer<int> direction, ends;
	smartLayer<uchar4> map;

	Rivers(Cell cell, float smallestRiver)
	{
		auto land = p.input();
		rain = p.input<float>("rain");
		auto light = p.add("shade", shade, land, cell);
		filled = p.add("filled", [](const Numbers &in, Numbers &out) { fill(in, out); }, land);
		lakes = p.add("lakes", depth, filled, land);
		direction = p.add("direction", findDirection, filled, cell);
		water = p.add("water", [](const Places &d, const Numbers &rain, Numbers &out) { collect(d, rain, out); }, direction, rain);
		auto rivers = p.add("rivers", findRivers, water, p.knob("smallest river", smallestRiver, 1, 20 * smallestRiver, smallestRiver / 10));
		ends = p.add("catchments", [](const Places &in, Places &out) { findEnds(in, out); }, direction);
		map = p.add("map", drawMap, land, light, lakes, rivers, ends, settings);
	}
	void run(const Numbers &land, const Numbers &rainfall)
	{
		p.setInput(rain, rainfall);
		p.run(land);
	}
};

// ---- the terrain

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
// hills on hills, higher at the top of the map
static Numbers makeLand(int w, int h, int seed)
{
	auto land = smartOwn<float>(w, h);
	smartFor2D(i, j, w, h, land)
	{
		float height = 0, size = 1, x = i / 190.0f + 5, y = j / 190.0f + 5;
		for (int octave = 0; octave < 8; octave++)
		{
			const float r = smoothRandom(x, y, seed + octave);
			height += size * (octave < 3 ? 1 - fabsf(2 * r - 1) : r); // the large ones have ridges
			const float turned = 0.8f * x - 0.6f * y;
			y = 2 * (0.6f * x + 0.8f * y); x = 2 * turned;
			size *= 0.46f;
		}
		land(i, j) = 700 * height + 1500 * (1 - j / (float)land.sizeY());
	};
	return land;
}

// a file of SRTM: one degree of the earth, as 16-bit numbers from north to south. its name says where: N36W113.hgt
static Numbers readLand(const char *path, int widest, Cell &cell)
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

// ---- is it right?

// the same with the best known methods for one core: the lowest cell first, and down the rivers in order
static int check(const Numbers &land, Cell cell, const char *name)
{
	const smartSize w = land.sizeX(), h = land.sizeY(), n = land.size();
	auto rain = smartOwn<float>(w, h);
	smartFor(i, n, rain) { rain[i] = 1; };
	Rivers rivers(cell, 100);
	rivers.run(land, rain);
	const std::vector<float> z = land.toVector(), filled = rivers.p.layer(rivers.filled).toVector(), water = rivers.p.layer(rivers.water).toVector();
	const std::vector<int> direction = rivers.p.layer(rivers.direction).toVector(), ends = rivers.p.layer(rivers.ends).toVector();

	std::vector<float> f(z.size(), 1e9f);
	std::priority_queue<std::pair<float, int>, std::vector<std::pair<float, int>>, std::greater<std::pair<float, int>>> open;
	for (int c = 0; c < (int)n; c++) if (atEdge(c % w, c / w, w, h)) { f[c] = z[c]; open.push({z[c], c}); }
	std::vector<int> order;
	std::vector<char> done(z.size(), 0);
	while (!open.empty())
	{
		const int c = open.top().second;
		open.pop();
		if (done[c]) continue;
		done[c] = 1;
		order.push_back(c);
		for (int d = 0; d < 8; d++)
		{
			const smartSize x = c % w + stepX(d), y = c / w + stepY(d);
			if (x < 0 || y < 0 || x >= w || y >= h || atEdge(x, y, w, h)) continue;
			const int o = (int)(x + w * y);
			const float level = std::max(z[o], f[c] + LITTLE);
			if (level < f[o]) { f[o] = level; open.push({level, o}); }
		}
	}
	std::vector<float> sum(z.size(), 1.0f);
	std::vector<int> end(z.size());
	std::vector<int> next(z.size(), -1);
	for (int c = 0; c < (int)n; c++) { const int d = steepest(f.data(), c % w, c / w, w, h, cell); if (d >= 0) next[c] = c + stepX(d) + (int)w * stepY(d); }
	for (size_t k = order.size(); k-- > 0;) if (next[order[k]] >= 0) sum[next[order[k]]] += sum[order[k]]; // from the highest
	for (int c : order) end[c] = next[c] < 0 ? c : end[next[c]];                                           // from the lowest

	size_t wrong[4] = {0, 0, 0, 0};
	double out = 0;
	for (int c = 0; c < (int)n; c++)
	{
		wrong[0] += filled[c] != f[c];
		wrong[1] += (direction[c] < 0 ? -1 : c + stepX(direction[c]) + (int)w * stepY(direction[c])) != next[c];
		wrong[2] += water[c] != sum[c];
		wrong[3] += ends[c] != end[c];
		if (direction[c] < 0) out += water[c];
	}
	printf("%s, %lld x %lld: different cells: filled %zu, direction %zu, water %zu, catchments %zu. rain that fell: %lld, that left the map: %.0f\n",
		name, (long long)w, (long long)h, wrong[0], wrong[1], wrong[2], wrong[3], (long long)n, out);
	return wrong[0] + wrong[1] + wrong[2] + wrong[3] == 0 && out == (double)n ? 0 : 1;
}

int main(int argc, char **argv)
try
{
#ifdef SMART_CUDA
	const int widest = 1201, w = 1080, h = 720;
#else
	const int widest = 401, w = 360, h = 240;
#endif
	Cell cell = {30, 30};
	if (argc > 1 && std::string(argv[1]) == "check")
	{
		int wrong = check(makeLand(w / 2, h / 2, 1), cell, "made up") + check(makeLand(97, 61, 7), {20, 31}, "small");
		auto flat = smartOwn<float>(64, 40); // the whole map is one lake, and one wall
		smartFor2D(i, j, 64, 40, flat) { flat(i, j) = i == 20 ? 50.0f : i == 0 || j == 0 || i == 63 || j == 39 ? 10.0f : 0.0f; };
		wrong += check(flat, cell, "flat");
		if (argc > 2) wrong += check(readLand(argv[2], widest, cell), cell, argv[2]);
		return wrong;
	}
	Numbers land = argc > 1 ? readLand(argv[1], widest, cell) : makeLand(w, h, 1);
	auto original = land.copy(), rain = smartOwn<float>(land.sizeX(), land.sizeY());
	smartFor(i, rain.size(), rain) { rain[i] = 1; };
	Rivers rivers(cell, land.size() / 4000.0f);
	const smartStats heights = smartMeasure(land);
	Settings settings = {0, (float)heights.low, (float)heights.high};
	rivers.settings = {settings};
	rivers.run(land, rain);

	if (argc > 2)
	{
		rivers.run(land, rain);
		rivers.p.save(argv[2]);
		smartSave(rivers.p.overview(1500, 900), (std::string(argv[2]) + "/overview.png").c_str());
		smartSave(rivers.p, (std::string(argv[2]) + "/process.png").c_str()); // boxes and arrows
		settings.catchments = 1;
		rivers.settings = {settings};
		rivers.p.run();
		smartSave(rivers.p.layer(rivers.map), (std::string(argv[2]) + "/map_catchments.png").c_str());
		printf("%.1f ms for all stages. saved %s\n", rivers.p.milliseconds(), argv[2]);
		return 0;
	}

	printf("hold the left mouse button to build a wall or to dig, and watch the rivers change\n"
		"W wall or dig   B catchments   P the pipeline: A all layers, left and right for one, up and down for the size of the smallest river   C back to the start   Escape closes\n");
	smartWindow window(land.sizeX() == land.sizeY() ? 900 : 1080, land.sizeX() == land.sizeY() ? 900 : 720, "Smart CUDA rivers");
	bool dig = false, inside = false, held = false;
	float lastX = 0, lastY = 0;
	while (window.isOpen())
	{
		if (window.pressed('W')) dig = !dig;
		if (window.pressed('B')) { settings.catchments = !settings.catchments; rivers.settings = {settings}; }
		if (window.pressed('P')) inside = !inside;
		if (window.pressed('C')) land = original;
		smartSize i, j;
		const bool now = !inside && window.mouse(i, j);
		if (now)
		{
			const float x1 = (float)i, y1 = (float)j, x0 = held ? lastX : x1, y0 = held ? lastY : y1, change = (settings.high - settings.low) * (dig ? -0.15f : 0.15f);
			const float size = land.sizeX() / 200.0f;
			smartFor2D(i, j, land.sizeX(), land.sizeY(), land, original) // a line from the last place of the mouse
			{
				const float dx = x1 - x0, dy = y1 - y0, length = dx * dx + dy * dy;
				float t = length > 0 ? ((i - x0) * dx + (j - y0) * dy) / length : 0;
				t = t < 0 ? 0 : t > 1 ? 1 : t;
				const float ax = i - x0 - t * dx, ay = j - y0 - t * dy, amount = change * fminf(1, fmaxf(0, 2 - sqrtf(ax * ax + ay * ay) / size));
				land(i, j) = change > 0 ? fmaxf(land(i, j), original(i, j) + amount) : fminf(land(i, j), original(i, j) + amount);
			};
			lastX = x1; lastY = y1;
		}
		held = now;
		rivers.run(land, rain);
		if (inside) { window.show(rivers.p); continue; }
		char text[120];
		snprintf(text, sizeof(text), "%s  %.1f ms", dig ? "dig" : "wall", rivers.p.milliseconds());
		window.label(text);
		window.show(rivers.p.layer(rivers.map));
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
