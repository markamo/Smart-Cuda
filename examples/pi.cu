// Pi from random points. A quarter of a circle covers pi / 4 of its square, so the share of the points that land
// inside it is about pi / 4. The graph shows how far off it is: 100 times more points give one more digit.
//
//     piExample                        live. space pauses, N starts again with new points, and keeps the old line. H shows how to move and zoom
//     piExample pictures               saves 4 pictures to a folder, without a window
//     piExample check                  compares the counts with a normal loop, and the error with the theory
#include "smartCuda_lib/smartCuda_window.h"

typedef unsigned long long Count;
const double pi = 3.14159265358979323846;
const double spread = 1.6421;                       // 4 * sqrt(p * (1 - p)) with p = pi / 4: one point is this far off, n points 1 / sqrt(n) of it
#ifdef SMART_CUDA
const Count mostPerFrame = 1ull << 30;
#else
const Count mostPerFrame = 1ull << 23;
#endif

// ---- the points

// point number k. it depends only on its number, so every thread can make its own, and they are the same on a CPU
struct Point { Count x, y; };                       // from 0 to 2^31: whole numbers have no rounding errors
smartAnywhere Point pointAt(Count k, Count seed)
{
	Count v = (k + (seed << 48) + 1) * 0x9E3779B97F4A7C15ull; // splitmix64: mixes the bits until they look random
	v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
	v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
	v ^= v >> 31;
	Point p;
	p.x = v >> 33;
	p.y = v & 0x7FFFFFFF;
	return p;
}
smartAnywhere bool isInside(Point p) { return p.x * p.x + p.y * p.y < 1ull << 62; }

// each thread counts many points for itself, and adds them to the total once. adding every point would make the threads wait for each other
const Count perThread = 4096;
smartCompute countInside(smartView<Count, smartWrite> inside, Count first, Count count, Count seed)
{
	const Count start = smartX() * perThread;
	Count mine = 0;
	for (Count k = start; k < start + perThread && k < count; k++) mine += isInside(pointAt(first + k, seed));
	if (mine > 0) atomicAdd(&inside[0], mine);
}
static void addPoints(smartMemory<Count> &inside, Count first, Count count, Count seed)
{
	smartLaunch(countInside, (smartSize)((count + perThread - 1) / perThread), inside, first, count, seed);
}

// ---- one estimate after the other, and its page: the points, and how far off it is

const int shownPoints = 20000;                      // the last ones are drawn
smartCompute placePoints(smartView<float, smartWrite> x, smartView<float, smartWrite> in, smartView<float, smartWrite> out, Count first, int from, int count, Count seed)
{
	if (smartX() >= count) return;
	const Point p = pointAt(first + smartX(), seed);
	const smartSize i = (from + smartX()) % shownPoints;
	x[i] = p.x / 2147483648.0f;
	const float y = p.y / 2147483648.0f;
	in[i] = isInside(p) ? y : NAN;                  // NaN is not drawn
	out[i] = isInside(p) ? NAN : y;
}
static std::string withSpaces(Count n);

struct Estimate
{
	smartMemory<Count> inside = smartOwn<Count>(1);
	smartMemory<float> x = smartOwn<float>(shownPoints), in = smartOwn<float>(shownPoints), out = smartOwn<float>(shownPoints);
	std::vector<double> points, errors, oldPoints, oldErrors;
	smartPage page = smartPage(2, 1);
	Count total = 0;
	double value = 0;
	int run = 0;

	Estimate()
	{
		std::vector<double> cx, cy, n, none, usual, twice, thrice;
		for (int k = 0; k <= 100; k++) { cx.push_back(sin(k * pi / 200)); cy.push_back(cos(k * pi / 200)); }
		for (int d = 0; d <= 13; d++) { n.push_back(pow(10, d)); usual.push_back(spread / sqrt(n[d])); twice.push_back(2 * usual[d]); thrice.push_back(3 * usual[d]); none.push_back(0); }
		page[0].equal().rangeX(0, 1).rangeY(0, 1).area(cx, cy, "circle").opacity(0.15f); // pi / 4 is this area
		page[1].logX().logY().rangeX(1, 1e13).rangeY(1e-7, 10).axes("points", "error")
			.band(n, none, thrice, "997 of 1000 tries").opacity(0.12f)       // three shades of one color, the strongest is the most likely
			.band(n, none, twice, "95 of 100").sameColor().opacity(0.2f)
			.band(n, none, usual, "68 of 100").sameColor().opacity(0.4f);
	}
	void again()
	{
		run++;
		oldPoints.insert(oldPoints.end(), points.begin(), points.end()); oldPoints.push_back(NAN); // a gap between two tries
		oldErrors.insert(oldErrors.end(), errors.begin(), errors.end()); oldErrors.push_back(NAN);
		points.clear(); errors.clear();
		total = 0; value = 0;
		inside = std::vector<Count>(1, 0);
	}
	void add(Count count)
	{
		addPoints(inside, total, count, run);
		const int fresh = (int)(count < shownPoints ? count : shownPoints);
		smartLaunch(placePoints, fresh, x, in, out, total, (int)(total % shownPoints), fresh, (Count)run);
		total += count;
		value = 4.0 * inside.get(0) / total;
		points.push_back((double)total); errors.push_back(fmax(fabs(value - pi), 1e-9));
	}
	smartPage &draw()
	{
		const smartSize n = total < (Count)shownPoints ? (smartSize)total : shownPoints;
		char text[100];
		snprintf(text, sizeof(text), "pi is about %.8f", value);
		page[0].title(text).scatter(x.slice(0, n), in.slice(0, n), "inside").scatter(x.slice(0, n), out.slice(0, n), "outside");
		snprintf(text, sizeof(text), "%s points, off by %.2g", withSpaces(total).c_str(), fabs(value - pi));
		page[1].title(text).line(oldPoints, oldErrors, "before").line(points, errors, "now");
		return page;
	}
	// more and more in each frame: every point at first, and twice as many about every second
	Count nextCount() const { const Count n = total / 80 + 1; return n < mostPerFrame ? n : mostPerFrame; }
};

static std::string withSpaces(Count n) // 1234567 becomes 1 234 567
{
	std::string s = std::to_string(n);
	for (int i = (int)s.size() - 3; i > 0; i -= 3) s.insert(i, " ");
	return s;
}

// ---- is it right?

static int check()
{
	bool good = true;
	auto report = [&](bool ok, const char *what) { printf("%s  %s\n", ok ? "good" : "BAD ", what); good = good && ok; };
	char text[200];

	const Count few = 3000001; // not a multiple of the points of a thread
	Count expected = 0;
	for (Count k = 0; k < few; k++) expected += isInside(pointAt(77 + k, 5));
	auto inside = smartOwn<Count>(1);
	addPoints(inside, 77, few, 5);
	snprintf(text, sizeof(text), "%llu of %llu points are inside, and a normal loop counts %llu", inside.get(0), few, expected);
	report(inside.get(0) == expected, text);

	const Count many = mostPerFrame * 4;
	inside = std::vector<Count>(1, 0);
	smartTimer timer;
	for (Count first = 0; first < many; first += mostPerFrame) addPoints(inside, first, mostPerFrame, 1);
	const double ms = timer.milliseconds(), value = 4.0 * inside.get(0) / many, usual = spread / sqrt((double)many);
	snprintf(text, sizeof(text), "%s points: %.7f, off by %.1e. usual are %.1e (%.3g billion points in a second)", withSpaces(many).c_str(), value, fabs(value - pi), usual, many / ms / 1e6);
	report(fabs(value - pi) < 3 * usual, text);

	// many small estimates, each with other points: how far are they off?
	double last = 0;
	for (Count n = 100; n <= 10000; n *= 100)
	{
		double sum = 0, squares = 0;
		const int estimates = 2000;
		for (int e = 0; e < estimates; e++)
		{
			Count hits = 0;
			for (Count k = 0; k < n; k++) hits += isInside(pointAt(e * n + k, 9));
			const double v = 4.0 * hits / n - pi;
			sum += v; squares += v * v;
		}
		const double off = sqrt(squares / estimates), theory = spread / sqrt((double)n);
		snprintf(text, sizeof(text), "%d estimates with %llu points are off by %.4f, and the theory says %.4f", estimates, n, off, theory);
		report(fabs(off / theory - 1) < 0.06 && fabs(sum / estimates) < 4 * theory / sqrt((double)estimates), text);
		if (last > 0) { snprintf(text, sizeof(text), "100 times more points are %.1f times closer", last / off); report(last / off > 9 && last / off < 11, text); }
		last = off;
	}
	return good ? 0 : 1;
}

int main(int argc, char **argv)
try
{
	if (argc > 1 && strcmp(argv[1], "check") == 0) return check();
	Estimate e;
	if (argc > 1)
	{
		for (Count until : {100ull, 3000ull, 100000ull, 10000000ull})
		{
			while (e.total < until) { const Count left = until - e.total, n = e.nextCount(); e.add(n < left ? n : left); }
			char path[1024];
			snprintf(path, sizeof(path), "%s/pi_%llu.png", argv[1], until);
			smartSave(e.draw(), path, 1320, 710);
			printf("%14s points: %.6f\n", withSpaces(until).c_str(), e.value);
		}
		return 0;
	}

	smartWindow window(1320, 710, "Smart CUDA pi");
	bool paused = false;
	while (window.isOpen())
	{
		if (window.pressed(GLFW_KEY_SPACE)) paused = !paused;
		if (window.pressed('N')) e.again();
		if (!paused) e.add(e.nextCount());
		window.show(e.draw());
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
