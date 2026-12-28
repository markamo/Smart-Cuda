// The terrain of an optimization with many parameters, guessed from the trials that the optimizer makes anyway.
//
// Two parameters are the ground and the error is the height. But the terrain depends on all other parameters too: every choice of them
// is another universe, with its own terrain. If the terrains have the same shape, the parameters do not interact.
//
//     universesExample                 live, with 17 parameters. see the keys below
//     universesExample trials.csv      your own trials: one line for each, in the order they were made,
//                                     the parameters first and the error last. the first line can have names
//     universesExample pictures folder saves pictures, without a window
//     universesExample check           compares the guessed terrains with the real ones
//
//     1 2 3      Rosenbrock, Griewank, Ackley       click a small map    choose those two parameters
//     T          the real terrain, or the guess     click a universe     go there. B goes back to the best trial
//     left right the parameter of the universes     drag the terrain     turn it. space pauses, R starts again
#include "smartCuda_lib/smartCuda_window.h"
#include <algorithm>
#include <string>

const int most = 32;       // parameters
const int mapSize = 24;    // points of a small map, in each direction
const int landSize = 96;   // and of the large terrain
const int universes = 7;
const float pi = 3.14159265f;

// ---- test functions. every parameter goes from 0 to 1 here, and is stretched to the usual range

enum Test { ROSENBROCK, GRIEWANK, ACKLEY, YOURS };
static const char *names[] = {"Rosenbrock", "Griewank", "Ackley", "your trials"};

smartAnywhere float errorOf(Test test, const float *u, int d)
{
	const float reach = test == ROSENBROCK ? 2.0f : test == GRIEWANK ? 600.0f : 5.0f;
	float a = 0, b = test == GRIEWANK ? 1.0f : 0.0f, before = 0;
	for (int k = 0; k < d; k++)
	{
		const float x = (2 * u[k] - 1) * reach;
		if (test == ROSENBROCK) { if (k > 0) a += 100 * (x - before * before) * (x - before * before) + (1 - before) * (1 - before); }
		else if (test == GRIEWANK) { a += x * x / 4000; b *= cosf(x / sqrtf(k + 1.0f)); }
		else { a += x * x; b += cosf(2 * pi * x); }
		before = x;
	}
	if (test == ROSENBROCK) return a;
	if (test == GRIEWANK) return 1 + a - b;
	return -20 * expf(-0.2f * sqrtf(a / d)) - expf(b / d) + 20 + 2.7182818f;
}

// ---- the optimizer: differential evolution. any other would do, only its trials are used

smartAnywhere float randomOf(unsigned int a, unsigned int b, unsigned int c) // from 0 to 1, the same for the same numbers
{
	unsigned long long x = ((unsigned long long)a << 32 | b) + 0x9E3779B97F4A7C15ull * (c + 1);
	x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
	x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
	return (float)((x ^ (x >> 31)) >> 40) / 16777216.0f;
}

// writes the trials of one round to columns from first
smartCompute makeTrials(smartView<float> people, smartView<float, smartWrite> trials, smartView<float, smartWrite> errors, int first, int round, int best, Test test)
{
	const int n = (int)smartX(), d = (int)people.sizeX(), count = (int)people.sizeY();
	if (n >= count) return;
	auto random = [&](int what) { return randomOf(round, n, what); };
	float x[most];
	const int a = (int)(random(0) * count), b = (int)(random(1) * count);
	const float step = 0.4f + 0.5f * random(2), follow = random(3) < 0.3f ? step : 0;
	for (int k = 0; k < d; k++)
	{
		x[k] = people(k, n);
		if (round == 0 || random(4 + 2 * k) < 0.8f) x[k] += follow * (people(k, best) - x[k]) + step * (people(k, a) - people(k, b));
		if (round == 0 || !(x[k] >= 0 && x[k] <= 1)) x[k] = random(5 + 2 * k);
		trials(k, first + n) = x[k];
	}
	errors[first + n] = errorOf(test, x, d);
}

// ---- the guess. a trial says something about its surroundings, in all directions (kriging, with a Matern 5/2 kernel)

smartAnywhere float likeness(float distance2, int d)
{
	const float r = sqrtf(5 * distance2) / (3 * sqrtf(d / 17.0f));
	return (1 + r + r * r / 3) * expf(-r);
}

// how far is each trial from the chosen ones? the farthest is the next. its number is in the low half
smartCompute findFarthest(smartView<float> trials, smartView<float, smartWrite> distances, smartView<unsigned long long, smartWrite> farthest, int count, int step)
{
	const int n = (int)smartX(), d = (int)trials.sizeX();
	if (n >= count) return;
	const int last = (int)(farthest[step] & 0xffffffff);
	float sum = 0;
	for (int k = 0; k < d; k++) { float x = trials(k, n) - trials(k, last); sum += x * x; }
	if (step == 0 || sum < distances[n]) distances[n] = sum;
	unsigned int bits;
	memcpy(&bits, &distances[n], sizeof(bits));
	atomicMax(&farthest[step + 1], (unsigned long long)bits << 32 | (unsigned int)n);
}
smartCompute eliminate(smartView<double, smartWrite> a, smartView<double, smartWrite> b, int p)
{
	const int j = (int)smartX(), i = (int)smartY() + p + 1, n = (int)b.size();
	if (i >= n || j > n || (j <= p)) return;
	const double part = a(p, i) / a(p, p);
	if (j == n) b[i] -= part * b[p]; else a(j, i) -= part * a(j, p);
}
smartCompute substitute(smartView<double> a, smartView<double, smartWrite> b, int p)
{
	const int i = (int)smartX();
	if (i < p) b[i] -= a(p, i) * b[p] / a(p, p);
}

smartAnywhere float guess(const float *chosen, const double *weights, int d, int count, const float *x)
{
	double sum = 0; // large numbers that almost cancel
	for (int c = 0; c < count; c++)
	{
		float distance = 0;
		for (int k = 0; k < d; k++) { float s = x[k] - chosen[k + d * c]; distance += s * s; }
		sum += weights[c] * likeness(distance, d);
	}
	return (float)sum;
}

struct Fit { float mean, scale; Test real; }; // real: use the test function itself. YOURS means the guess
struct Slice { int x, y, other; float value; }; // two parameters are the ground, and if other >= 0, that one has this value

// a map for each slice, all through the same place
smartCompute drawSlices(smartView<float> chosen, smartView<double> weights, smartView<float> here, smartView<Slice> slices, smartView<float, smartWrite> maps, Fit fit)
{
	smartSize i = smartX(), j = smartY(), s = smartZ();
	if (i >= maps.sizeX() || j >= maps.sizeY() || s >= slices.size()) return;
	float x[most];
	for (int k = 0; k < here.size(); k++) x[k] = here[k];
	const Slice slice = slices[s];
	if (slice.other >= 0) x[slice.other] = slice.value;
	x[slice.x] = (i + 0.5f) / maps.sizeX();
	x[slice.y] = (j + 0.5f) / maps.sizeY();
	maps(i, j, s) = fit.real != YOURS ? errorOf(fit.real, x, (int)here.size()) : fit.mean + fit.scale * guess(chosen.data(), weights.data(), (int)here.size(), (int)weights.size(), x);
}

// ---- comparing

static std::vector<float> ranks(const std::vector<float> &v)
{
	std::vector<int> order(v.size());
	for (int i = 0; i < (int)v.size(); i++) order[i] = i;
	std::sort(order.begin(), order.end(), [&](int a, int b) { return v[a] < v[b]; });
	std::vector<float> r(v.size());
	for (int i = 0; i < (int)v.size(); i++) r[order[i]] = (float)i;
	return r;
}
// do both have the same high and low places? 1: exactly, 0: no relation
static double agreement(const std::vector<float> &a, const std::vector<float> &b)
{
	std::vector<float> x = ranks(a), y = ranks(b);
	double m = (x.size() - 1) / 2.0, xy = 0, xx = 0, yy = 0;
	for (size_t i = 0; i < x.size(); i++) { xy += (x[i] - m) * (y[i] - m); xx += (x[i] - m) * (x[i] - m); yy += (y[i] - m) * (y[i] - m); }
	return xx > 0 && yy > 0 ? xy / sqrt(xx * yy) : 0;
}
// how much of a map is left without the part of each parameter alone. 0: they do not interact
static float interaction(const float *map, int n)
{
	std::vector<double> x(n), y(n);
	double all = 0, sum = 0;
	for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) { x[i] += map[i + n * j] / n; y[j] += map[i + n * j] / n; all += map[i + n * j] / n / n; }
	for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) { double left = map[i + n * j] - x[i] - y[j] + all; sum += left * left; }
	return (float)sqrt(sum / n / n);
}

struct Explorer
{
	int d, people = 80, count = 0, round = 0, centers;
	Test test;
	smartMemory<float> now, nowErrors, trials, errors; // trials(k, n) is parameter k of trial n
	smartMemory<float> chosen, here;
	smartMemory<double> weights;
	Fit fit = {0, 1, YOURS};
	int best = 0;
	float bestError = INFINITY;
	double foresight = NAN; // did the last guess know the errors of the trials that came after it?
	std::vector<Slice> pairs;
	std::vector<std::string> titles; // of the parameters

	Explorer(Test _test, int _d, int capacity, int _centers = 1024) : d(_d), centers(_centers), test(_test)
	{
		if (d < 2 || d > most) smartFail("this needs 2 to %lld parameters, not %lld", (long long)most, (long long)d);
		now = smartOwn<float>(d, people);
		nowErrors = std::vector<float>(people, INFINITY);
		trials = smartOwn<float>(d, capacity);
		errors = smartOwn<float>(capacity);
		here = std::vector<float>(d, 0.5f);
		for (int k = 0; k < d; k++) titles.push_back("parameter " + std::to_string(k + 1));
		for (int y = 0; y < d; y++) for (int x = y + 1; x < d; x++) pairs.push_back(Slice{x, y, -1, 0});
	}
	bool full() const { return count + people > errors.size(); }

	void optimize(int rounds)
	{
		for (int r = 0; r < rounds && !full(); r++, round++)
		{
			int bestPerson = 0;
			std::vector<float> e = nowErrors.toVector();
			for (int n = 1; n < people; n++) if (e[n] < e[bestPerson]) bestPerson = n;
			smartLaunch(makeTrials, people, now, trials, errors, count, round, bestPerson, test);
			const int first = count;
			smartFor(n, people, now, nowErrors, trials, errors) // the better one stays
			{
				if (!(errors[first + n] < nowErrors[n])) return;
				nowErrors[n] = errors[first + n];
				for (int k = 0; k < now.sizeX(); k++) now(k, n) = trials(k, first + n);
			};
			count += people;
		}
		findBest();
	}
	void findBest()
	{
		std::vector<float> e = errors.slice(0, count).toVector();
		best = (int)(std::min_element(e.begin(), e.end()) - e.begin());
		bestError = e[best];
	}
	void forget() { chosen.clean(); weights.clean(); }
	void goToBest() { here = trials.slice(best, 1); }

	// learns from trials that cover the space well. only taking good ones would forget the hills
	void learn(int known)
	{
		const int m = known < centers ? known : centers;
		auto distances = smartOwn<float>(known);
		auto farthest = smartOwn<unsigned long long>(m + 1);
		farthest.slice(0, 1) = std::vector<unsigned long long>{(unsigned long long)(best < known ? best : 0)};
		for (int s = 0; s < m; s++) smartLaunch(findFarthest, known, trials, distances, farthest, known, s);

		auto places = smartOwn<float>(d, m); // = would copy, and the size is not the same as before
		auto parts = smartOwn<double>(m);
		swap(chosen, places);
		swap(weights, parts);
		auto a = smartOwn<double>(m, m);
		auto b = smartOwn<double>(m);
		smartFor(c, m, chosen, trials, errors, farthest, b)
		{
			const smartSize from = (smartSize)(farthest[c] & 0xffffffff);
			for (int k = 0; k < chosen.sizeX(); k++) chosen(k, c) = trials(k, from);
			b[c] = errors[from];
		};
		std::vector<double> e = b.toVector();
		double mean = 0, spread = 0;
		for (double v : e) mean += v / m;
		for (double v : e) spread += (v - mean) * (v - mean) / m;
		fit = Fit{(float)mean, (float)(spread > 0 ? sqrt(spread) : 1), YOURS};
		for (double &v : e) v = (v - mean) / fit.scale;
		b = e;
		smartFor2D(i, j, m, m, a, chosen)
		{
			double distance = 0;
			for (int k = 0; k < chosen.sizeX(); k++) { double s = chosen(k, i) - chosen(k, j); distance += s * s; }
			const double r = sqrt(5 * distance) / (3 * sqrt(chosen.sizeX() / 17.0));
			a(i, j) = (1 + r + r * r / 3) * exp(-r) + (i == j ? 1e-3 : 0);
		};
		for (int p = 0; p < m - 1; p++) smartLaunch(eliminate, {m + 1, m - p - 1}, a, b, p);
		for (int p = m - 1; p > 0; p--) smartLaunch(substitute, p, a, b, p);
		smartFor(i, m, a, b, weights) { weights[i] = b[i] / a(i, i); };
		smartWait(); // the memory above is about to be freed
	}

	// the usual 2D plot: the average of the trials near each place, whatever their other parameters were
	std::vector<float> plot2D(int px, int py, int size)
	{
		auto result = smartOwn<float>(size, size);
		const int known = count;
		smartFor2D(i, j, size, size, result, trials, errors)
		{
			float sum = 0, all = 0;
			for (int n = 0; n < known; n++)
			{
				float x = (i + 0.5f) / size - trials(px, n), y = (j + 0.5f) / size - trials(py, n), w = expf(-(x * x + y * y) / (2 * 0.06f * 0.06f)) + 1e-30f;
				sum += w * errors[n]; all += w;
			}
			result(i, j) = sum / all;
		};
		return result.toVector();
	}

	// how well does the guess know trials that it has not seen?
	void judge(int first, int last)
	{
		if (weights.size() == 0 || last - first < 20) return;
		auto guessed = smartOwn<float>(last - first);
		const Fit f = fit;
		smartFor(n, last - first, trials, guessed, chosen, weights)
		{
			float x[most];
			for (int k = 0; k < trials.sizeX(); k++) x[k] = trials(k, first + n);
			guessed[n] = f.mean + f.scale * guess(chosen.data(), weights.data(), (int)trials.sizeX(), (int)weights.size(), x);
		};
		foresight = agreement(guessed.toVector(), errors.slice(first, last - first).toVector());
	}

	std::vector<float> maps(const std::vector<Slice> &which, int size, bool real)
	{
		smartMemory<Slice> slices;
		slices = which;
		auto result = smartOwn<float>(size, size, (smartSize)which.size());
		Fit f = fit;
		if (real) f.real = test;
		smartLaunch(drawSlices, result.shape(), chosen, weights, here, slices, result, f);
		return result.toVector();
	}
};

// ---- drawing

struct Area { int x, y, w, h; }; // of the picture

smartAnywhere uchar4 paintHeight(float t, float light) // 0 is the lowest. with a dark line between the levels
{
	const float level = t * 14, edge = level - floorf(level);
	uchar4 c = smartDetail::heatColor(0.08f + 0.92f * t);
	if (edge < 0.08f) light *= 0.55f;
	return make_uchar4((unsigned char)(c.x * light), (unsigned char)(c.y * light), (unsigned char)(c.z * light), 255);
}

// maps next to each other, or in the upper half of a table with the interactions in the lower half
smartCompute drawMaps(smartView<float> maps, smartView<float> strength, smartView<float> marks, smartView<uchar4, smartWrite> picture, Area area, int across, bool table, int selected)
{
	const int i = (int)smartX(), j = (int)smartY(), n = (int)maps.sizeX(), cell = area.w / across;
	if (i >= cell * across || j >= (table ? cell * across : cell)) return;
	int column = i / cell, row = j / cell, x = i % cell, y = j % cell, k = column;
	uchar4 c = make_uchar4(28, 28, 40, 255);
	if (table) // the number of the pair, for column > row
	{
		const int a = column > row ? column : row, b = column > row ? row : column;
		k = b * across - b * (b + 1) / 2 + a - b - 1;
		if (a == b) k = -1;
	}
	const bool map = k >= 0 && (!table || column > row);
	if (map) c = paintHeight(smartDetail::smoothAt(maps, smartDetail::Vector{(x + 0.5f) * n / cell, n - (y + 0.5f) * n / cell, k + 0.5f}), 1);
	else if (k >= 0) { float s = strength[k]; c = make_uchar4((unsigned char)(20 + 60 * s), (unsigned char)(20 + 220 * s), (unsigned char)(30 + 200 * s), 255); }
	if (map && marks.size() > 0) // where we are
	{
		float dx = (x + 0.5f) / cell - marks(0, k), dy = 1 - (y + 0.5f) / cell - marks(1, k);
		if (dx * dx + dy * dy < 9.0f / (cell * cell)) c = make_uchar4(80, 255, 120, 255);
	}
	const int border = k == selected && k >= 0 ? (cell > 60 ? 3 : 2) : 1;
	if (x < border || y < border || x >= cell - border || y >= cell - border) c = k == selected && k >= 0 ? make_uchar4(80, 255, 120, 255) : make_uchar4(10, 10, 16, 255);
	picture(area.x + i, area.y + j) = c;
}

smartAnywhere float landAt(const smartView<float> &land, float x, float z) // x and z from -1 to 1
{
	const int n = (int)land.sizeX();
	float u = (x + 1) * 0.5f * (n - 1), v = (z + 1) * 0.5f * (n - 1);
	int i = (int)u, j = (int)v;
	i = i < 0 ? 0 : i > n - 2 ? n - 2 : i;
	j = j < 0 ? 0 : j > n - 2 ? n - 2 : j;
	u -= i; v -= j;
	return (1 - v) * ((1 - u) * land(i, j) + u * land(i + 1, j)) + v * ((1 - u) * land(i, j + 1) + u * land(i + 1, j + 1));
}
smartCompute drawLand(smartView<float> land, smartView<uchar4, smartWrite> picture, Area area, smartDetail::Eye eye, float pinX, float pinZ)
{
	using namespace smartDetail;
	const int i = (int)smartX(), j = (int)smartY();
	if (i >= area.w || j >= area.h) return;
	const float tall = 0.8f, bottom = -0.55f, foot = -0.45f, step = 0.01f; // the land goes from foot to foot + tall
	const Vector along = eye.ray(i + 0.5f, j + 0.5f);
	auto height = [&](Vector p) { return foot + tall * landAt(land, p.x, p.z); };
	uchar4 c = background();
	const float from[3] = {eye.position.x + 1, eye.position.y - bottom, eye.position.z + 1}, way[3] = {along.x, along.y, along.z}, size[3] = {2, tall + 0.4f, 2};
	float in, out;
	int side;
	if (crossBox(from, way, size, in, out, side))
		for (float t = in + 1e-4f; t < out; t += step)
		{
			Vector p = eye.position + along * t;
			const float dx = p.x - pinX, dz = p.z - pinZ; // the pin that shows where we are
			if (dx * dx + dz * dz < 0.0002f && p.y > height(p)) { c = make_uchar4(80, 255, 120, 255); break; }
			if (p.y > height(p)) continue;
			if (t < in + step * 0.5f) { c = make_uchar4(60, 60, 75, 255); break; } // the cut side
			float above = t - step, below = t;
			for (int k = 0; k < 8; k++) { float m = 0.5f * (above + below); p = eye.position + along * m; if (p.y > height(p)) above = m; else below = m; }
			const float e = 0.015f;
			Vector normal = unit(Vector{height(p - Vector{e, 0, 0}) - height(p + Vector{e, 0, 0}), 2 * e, height(p - Vector{0, 0, e}) - height(p + Vector{0, 0, e})});
			float light = dot(normal, unit(Vector{0.5f, 0.8f, 0.3f}));
			c = paintHeight(landAt(land, p.x, p.z), 0.35f + 0.65f * (light > 0 ? light : 0));
			break;
		}
	picture(area.x + i, area.y + j) = c;
}

// to 0 to 1, for each group of maps. the square root shows more of the valleys
static void normalize(std::vector<float> &maps, int size, int together)
{
	const size_t each = (size_t)size * size * together;
	for (size_t g = 0; g + each <= maps.size(); g += each)
	{
		const float low = *std::min_element(&maps[g], &maps[g] + each), high = *std::max_element(&maps[g], &maps[g] + each);
		for (size_t i = g; i < g + each; i++) maps[i] = high > low ? sqrtf((maps[i] - low) / (high - low)) : 0;
	}
}

struct View
{
	static const int w = 1440, h = 860;
	Area land = {0, 0, 850, 690}, row = {10, 720, 840, 120}, table = {870, 40, 560, 560};
	smartMemory<uchar4> picture = smartOwn<uchar4>(w, h);
	int selected = 0, other = 2;
	bool real = false;
	smartCamera camera;
	std::vector<float> strengths;

	void draw(Explorer &e)
	{
		const std::vector<float> here = e.here.toVector();
		const Slice pair = e.pairs[selected];
		while (other == pair.x || other == pair.y) other = (other + 1) % e.d;
		std::vector<Slice> parallel;
		for (int u = 0; u < universes; u++) parallel.push_back(Slice{pair.x, pair.y, other, (u + 0.5f) / universes});

		std::vector<float> small = e.maps(e.pairs, mapSize, real), side = e.maps(parallel, 64, real), large = e.maps({pair}, landSize, real);
		strengths.clear();
		for (size_t k = 0; k < e.pairs.size(); k++) strengths.push_back(interaction(&small[k * mapSize * mapSize], mapSize));
		std::vector<float> relative = strengths, marks, sideMarks;
		const float strongest = *std::max_element(relative.begin(), relative.end());
		for (float &s : relative) s = strongest > 0 ? s / strongest : 0;
		for (const Slice &p : e.pairs) { marks.push_back(here[p.x]); marks.push_back(here[p.y]); }
		normalize(small, mapSize, 1);
		normalize(side, 64, universes); // the same colors in all universes
		normalize(large, landSize, 1);

		auto smallMaps = smartOwn<float>(mapSize, mapSize, (smartSize)e.pairs.size()), sideMaps = smartOwn<float>(64, 64, universes), largeMap = smartOwn<float>(landSize, landSize);
		auto where = smartOwn<float>(2, (smartSize)e.pairs.size());
		smartMemory<float> strength, nowhere;
		smallMaps = small; sideMaps = side; largeMap = large; strength = relative; where = marks;
		smartFor(i, picture.size(), picture) { picture[i] = make_uchar4(12, 12, 20, 255); };
		camera.zoom = 1.25f;
		smartLaunch(drawLand, {land.w, land.h}, largeMap, picture, land, smartDetail::eyeOf(camera, land.w, land.h), 2 * here[pair.x] - 1, 2 * here[pair.y] - 1);
		int current = (int)(here[other] * universes);
		smartLaunch(drawMaps, {row.w, row.h}, sideMaps, strength, nowhere, picture, row, universes, false, current >= universes ? universes - 1 : current);
		smartLaunch(drawMaps, {table.w, table.h}, smallMaps, strength, where, picture, table, e.d, true, selected);
		smartWait();
	}
};

// ---- your own trials

static Explorer readTrials(const char *path)
{
	FILE *f = fopen(path, "r");
	if (!f) smartFail("cannot open this file with trials");
	std::vector<std::vector<float>> lines;
	std::vector<std::string> titles;
	static char text[65536];
	while (fgets(text, sizeof(text), f))
	{
		std::vector<float> line;
		for (char *p = text; *p;)
		{
			char *end;
			float v = strtof(p, &end);
			if (end == p) { if (*p != ',' && *p != ';' && !isspace((unsigned char)*p)) { line.clear(); break; } p++; continue; } // a line with names
			line.push_back(v);
			p = end;
		}
		if (lines.empty() && line.empty() && titles.empty())
		{
			std::string words = text;
			for (char *w = strtok(&words[0], ",;\t\r\n "); w; w = strtok(NULL, ",;\t\r\n ")) titles.push_back(std::string(w).substr(0, 16));
		}
		bool fine = line.size() > 2 && (lines.empty() || line.size() == lines[0].size());
		for (float v : line) fine = fine && v - v == 0;
		if (fine) lines.push_back(line);
	}
	fclose(f);
	if (lines.size() < 20) smartFail("this file has %lld usable lines. it needs at least 20, each with the parameters and then the error", (long long)lines.size());
	const int d = (int)lines[0].size() - 1, lineCount = (int)lines.size();

	// interactions only show when several parameters change at once. how often did that happen?
	int single = 0, bestLine = 0;
	for (int i = 1; i < lineCount; i++)
	{
		int changed = 0;
		for (int k = 0; k < d; k++) changed += lines[i][k] != lines[bestLine][k];
		single += changed <= 1;
		if (lines[i][d] < lines[bestLine][d]) bestLine = i;
	}
	std::sort(lines.begin(), lines.end()); // the same trial twice says nothing new
	lines.erase(std::unique(lines.begin(), lines.end(), [&](const std::vector<float> &a, const std::vector<float> &b) { return std::equal(a.begin(), a.end() - 1, b.begin()); }), lines.end());
	const int n = (int)lines.size();
	printf("%d trials, %d of them different\n", lineCount, n);
	if (single > 0.8 * lineCount)
		printf("CAREFUL: %.0f %% of the trials changed at most one parameter of the best trial so far. they show what each parameter does\n"
			"alone, but hardly how parameters interact: do not trust the interactions, or terrains far from the best trial.\n"
			"add trials that change all parameters at once, for example at random places\n", 100.0 * single / lineCount);
	if (n < 20) smartFail("only %lld trials are different. this needs at least 20", (long long)n);

	Explorer e(YOURS, d, n);
	if ((int)titles.size() > d) for (int k = 0; k < d; k++) e.titles[k] = titles[k];
	std::vector<float> all, errors;
	for (int k = 0; k < d; k++)
	{
		float low = INFINITY, high = -INFINITY;
		for (auto &l : lines) { low = fminf(low, l[k]); high = fmaxf(high, l[k]); }
		printf("  %s: %g to %g\n", e.titles[k].c_str(), low, high);
		for (auto &l : lines) l[k] = high > low ? (l[k] - low) / (high - low) : 0.5f;
	}
	unsigned int seed = 1; // mixed, so that the ones that are kept for judging are not all from the end
	for (int i = n - 1; i > 0; i--) { seed = seed * 1664525u + 1013904223u; std::swap(lines[i], lines[(size_t)((seed >> 8) % (i + 1))]); }
	for (auto &l : lines) { all.insert(all.end(), l.begin(), l.end() - 1); errors.push_back(l[d]); }
	e.trials = all;
	e.errors = errors;
	e.count = n;
	e.findBest();
	e.learn(n * 4 / 5);
	e.judge(n * 4 / 5, n);
	e.learn(n);
	e.goToBest();
	return e;
}
static void printStrongest(const Explorer &e, std::vector<float> strengths, int howMany)
{
	const float strongest = *std::max_element(strengths.begin(), strengths.end());
	for (int s = 0; s < howMany && s < (int)strengths.size(); s++)
	{
		const int k = (int)(std::max_element(strengths.begin(), strengths.end()) - strengths.begin());
		printf("  %s and %s: %.0f %%\n", e.titles[e.pairs[k].y].c_str(), e.titles[e.pairs[k].x].c_str(), strongest > 0 ? 100 * strengths[k] / strongest : 0);
		strengths[k] = -1;
	}
}

// ---- is the guess right?

static bool check()
{
#ifdef SMART_CUDA
	const int amounts[] = {2000, 5040, 15040}, centers = 1024;
#else
	const int amounts[] = {2000, 5040}, centers = 512;
#endif
	const int cells = mapSize * mapSize, elsewhere = 3;
	bool fine = true;
	printf("17 parameters, 136 pairs. agreement with the real terrain: 1 is perfect, 0 is no relation\n"
		"2D plot: the average of the trials near each place. guess: from all parameters\n\n"
		"                          best universe      other universes    interacting pairs found\n"
		"               trials    2D plot  guess      2D plot  guess      2D plot  guess\n");
	for (Test test : {ROSENBROCK, GRIEWANK, ACKLEY})
	{
		Explorer e(test, 17, 15040, centers);
		for (int amount : amounts)
		{
			while (e.count < amount && !e.full()) e.optimize(1);
			e.learn(e.count);
			std::vector<float> plots;
			for (const Slice &p : e.pairs) { std::vector<float> one = e.plot2D(p.x, p.y, mapSize); plots.insert(plots.end(), one.begin(), one.end()); }
			auto compare = [&](const std::vector<float> &guessed, const std::vector<float> &real) {
				double sum = 0;
				for (int k = 0; k < 136; k++) sum += agreement(std::vector<float>(&guessed[k * cells], &guessed[k * cells] + cells), std::vector<float>(&real[k * cells], &real[k * cells] + cells)) / 136;
				return sum;
			};
			auto found = [&](const std::vector<float> &maps) { // in Rosenbrock only neighbours interact: 16 of the 136 pairs
				std::vector<float> s;
				int count = 0;
				for (int k = 0; k < 136; k++) s.push_back(interaction(&maps[k * cells], mapSize));
				for (int t = 0; t < 16; t++) { int k = (int)(std::max_element(s.begin(), s.end()) - s.begin()); count += e.pairs[k].x == e.pairs[k].y + 1; s[k] = -1; }
				return count;
			};
			double flat = 0, full = 0, flatThere = 0, fullThere = 0;
			for (int u = 0; u < elsewhere; u++) // the other parameters at random values
			{
				std::vector<float> place(17);
				for (int k = 0; k < 17; k++) place[k] = randomOf(12345, u, k);
				e.here = place;
				std::vector<float> real = e.maps(e.pairs, mapSize, true);
				flatThere += compare(plots, real) / elsewhere;
				fullThere += compare(e.maps(e.pairs, mapSize, false), real) / elsewhere;
			}
			e.goToBest();
			std::vector<float> real = e.maps(e.pairs, mapSize, true), guessed = e.maps(e.pairs, mapSize, false);
			flat = compare(plots, real);
			full = compare(guessed, real);
			printf("  %-10s %7d %10.2f %6.2f %12.2f %6.2f", names[test], e.count, flat, full, flatThere, fullThere);
			if (test == ROSENBROCK) printf(" %8d/16 %3d/16", found(plots), found(guessed));
			printf("\n");
			fine = fine && full > 0.9 && fullThere > 0.8;
		}
	}
	return fine;
}

int main(int argc, char **argv)
try
{
	if (argc > 1 && strcmp(argv[1], "check") == 0) return check() ? 0 : 1;
	View view;
	if (argc > 2 && strcmp(argv[1], "pictures") == 0)
	{
		for (Test test : {ROSENBROCK, GRIEWANK, ACKLEY})
			for (int real = 0; real < 2; real++)
			{
				Explorer e(test, 17, 5040);
				while (!e.full()) e.optimize(1);
				e.learn(e.count);
				e.goToBest();
				view.real = real;
				view.draw(e);
				char path[1024];
				snprintf(path, sizeof(path), "%s/universes_%s_%s.png", argv[2], names[test], real ? "real" : "guess");
				smartSave(view.picture, path);
			}
		return 0;
	}

	const bool yours = argc > 1;
	Test test = ROSENBROCK;
	Explorer e = yours ? readTrials(argv[1]) : Explorer(test, 17, 15040);
	if (yours)
	{
		view.draw(e);
		printf("%d trials, best error %g. agreement with trials it had not seen: %.2f\nstrongest interactions around the best trial:\n", e.count, e.bestError, e.foresight);
		printStrongest(e, view.strengths, 10);
		if (argc > 2) { smartSave(view.picture, argv[2]); return 0; }
	}

	smartWindow window(View::w, View::h, "Smart CUDA universes");
	bool paused = false, follow = true, held = false, changed = true;
	smartSize x, y, lastX = 0, lastY = 0;
	while (window.isOpen())
	{
		int next = -1;
		for (int k = 0; k < 3; k++) if (!yours && window.pressed('1' + k)) next = k;
		if (!yours && window.pressed(GLFW_KEY_R)) next = test;
		if (next >= 0) { test = (Test)next; e.forget(); e = Explorer(test, 17, 15040); follow = changed = true; }
		if (window.pressed(GLFW_KEY_SPACE)) paused = !paused;
		if (!yours && window.pressed(GLFW_KEY_T)) { view.real = !view.real; changed = true; }
		if (window.pressed(GLFW_KEY_B)) { follow = true; e.goToBest(); changed = true; }
		const int turn = window.pressed(GLFW_KEY_RIGHT) - window.pressed(GLFW_KEY_LEFT);
		for (int tries = 0; turn != 0 && tries < 3; tries++) // the next one that is not already the ground
		{
			view.other = (view.other + turn + e.d) % e.d;
			changed = true;
			if (view.other != e.pairs[view.selected].x && view.other != e.pairs[view.selected].y) break;
		}
		const bool now = window.mouse(x, y);
		if (now)
		{
			const int cell = view.table.w / e.d, column = ((int)x - view.table.x) / cell, row = ((int)y - view.table.y) / cell;
			if (x >= view.table.x && y >= view.table.y && column < e.d && row < e.d && column != row)
			{
				for (int k = 0; k < (int)e.pairs.size(); k++)
					if ((e.pairs[k].x == column && e.pairs[k].y == row) || (e.pairs[k].x == row && e.pairs[k].y == column)) view.selected = k;
				changed = true;
			}
			else if (y >= view.row.y && x >= view.row.x && x < view.row.x + view.row.w)
			{
				const float value = ((x - view.row.x) / (view.row.w / universes) + 0.5f) / universes;
				std::vector<float> place = e.here.toVector();
				place[view.other] = value;
				e.here = place;
				follow = false;
				changed = true;
			}
			else if (held && x < view.land.w && y < view.land.h)
			{
				view.camera.yaw -= (x - lastX) * 0.006f;
				view.camera.pitch = fminf(1.5f, fmaxf(0.1f, view.camera.pitch + (y - lastY) * 0.006f));
				changed = true;
			}
		}
		held = now; lastX = x; lastY = y;

		if (!yours && !paused && !e.full())
		{
			const int before = e.count;
			e.optimize(2);
			e.judge(before, e.count);
			e.learn(e.count);
			if (follow) e.goToBest();
			changed = true;
		}
		if (changed) view.draw(e);
		changed = false;

		const Slice pair = e.pairs[view.selected];
		char text[160];
		snprintf(text, sizeof(text), "%s, %d parameters. %s\n%d trials, best error %.4g\nranks unseen trials: %.2f", names[e.test], e.d,
			view.real ? "REAL terrain" : "guessed terrain", e.count, e.bestError, e.foresight);
		window.label(text);
		window.clearLabels();
		char where[64];
		snprintf(where, sizeof(where), "ground: %.16s and %.16s", e.titles[pair.x].c_str(), e.titles[pair.y].c_str());
		window.label(20, 660, where);
		snprintf(where, sizeof(where), "other universes: %.16s from low to high", e.titles[view.other].c_str());
		window.label(20, 703, where);
		window.label(880, 22, "all pairs. above: terrains");
		window.label(880, 620, "below: how strongly they interact");
		window.show(view.picture);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
