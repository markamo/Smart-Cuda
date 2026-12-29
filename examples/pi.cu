// Pi from random points. A quarter of a circle covers pi / 4 of its square, so the share of the points that land
// inside it is about pi / 4. The graph shows how far off it is: 100 times more points give one more digit.
//
//     piExample                        live. space pauses, R starts again with other points, and keeps the old line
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

// ---- the picture

const int side = 640, squareX = 30, squareY = 40;                                  // the square with the points
const int graphX = 760, graphY = 40, graphW = 530, graphH = 600;                   // the graph
const int width = 1320, height = 710, runs = 24;
const float mostDigits = 13, highest = 1, lowest = -7;                             // the graph: 1 to 10^13 points, and an error of 10 to 10^-7

// new points are bright. more than 0: inside the circle, less: outside
smartCompute addDots(smartView<float, smartWrite> dots, Count first, Count seed, int count, int radius)
{
	if (smartX() >= count) return;
	const Point p = pointAt(first + smartX(), seed);
	const int x = (int)((p.x * side) >> 31), y = side - 1 - (int)((p.y * side) >> 31);
	for (int j = y - radius; j <= y + radius; j++)
		for (int i = x - radius; i <= x + radius; i++)
			if (i >= 0 && j >= 0 && i < side && j < side && (i - x) * (i - x) + (j - y) * (j - y) <= radius * radius)
				dots(i, j) = isInside(p) ? 1.0f : -1.0f; // two points in one place: one of them wins
}
smartCompute fade(smartView<float, smartWrite> dots)
{
	const smartSize i = smartX();
	if (i >= dots.size() || dots[i] == 0) return;
	const float v = fabsf(dots[i]), next = 0.6f + (v - 0.6f) * 0.9f;
	dots[i] = dots[i] > 0 ? next : -next;
}

smartAnywhere uchar4 gray(float v) { return make_uchar4((unsigned char)v, (unsigned char)v, (unsigned char)(v + 6), 255); }
smartAnywhere float rowOf(float digits) { return graphY + (highest - digits) / (highest - lowest) * graphH; }

smartCompute paint(smartView<float> dots, smartView<float> lines, smartView<uchar4, smartWrite> picture, int run)
{
	const int i = (int)smartX(), j = (int)smartY();
	if (i >= picture.sizeX() || j >= picture.sizeY()) return;
	uchar4 c = gray(14);

	const int x = i - squareX, y = j - squareY;
	if (x >= 0 && y >= 0 && x < side && y < side)
	{
		const float v = dots(x, y), far = sqrtf((x + 0.5f) * (x + 0.5f) + (side - y - 0.5f) * (side - y - 0.5f)) - side;
		c = v > 0 ? make_uchar4((unsigned char)(255 * v), (unsigned char)(165 * v), (unsigned char)(40 * v), 255)
			: v < 0 ? make_uchar4((unsigned char)(-40 * v), (unsigned char)(-130 * v), (unsigned char)(-230 * v), 255) : gray(26);
		if (fabsf(far) < 0.9f) c = gray(235);
	}

	const int column = i - graphX;
	if (column >= 0 && j >= graphY && column < graphW && j < graphY + graphH)
	{
		// how far off the theory expects it: 68 of 100 runs are in the lighter area, 95 in both
		const float points = column * mostDigits / graphW, usual = rowOf(log10f((float)spread) - points / 2), twice = rowOf(log10f(2 * (float)spread) - points / 2);
		c = gray(j > usual ? 52 : j > twice ? 38 : 24);
		const float line = points - floorf(points), step = mostDigits / graphW;
		for (int d = (int)lowest; d <= (int)highest; d++) if ((int)rowOf((float)d) == j) c = gray(75);
		if (line < step) c = gray(75);
		for (int r = 0; r < runs; r++) // the one of now is last, on top
		{
			const int row = (run + 1 + r) % runs;
			const float now = lines(column, row), before = column > 0 ? lines(column - 1, row) : now;
			if (isnan(now)) continue;
			const float a = rowOf(now), b = isnan(before) ? a : rowOf(before), thick = row == run ? 1.5f : 0.6f;
			if (j + 0.5f >= (a < b ? a : b) - thick && j + 0.5f <= (a < b ? b : a) + thick) c = row == run ? make_uchar4(255, 190, 60, 255) : make_uchar4(90, 125, 160, 255);
		}
	}
	picture(i, j) = c;
}

// ---- one estimate after the other

struct Estimate
{
	smartMemory<Count> inside = smartOwn<Count>(1);
	smartMemory<float> dots = smartOwn<float>(side, side), lines = smartOwn<float>(graphW, runs);
	smartMemory<uchar4> picture = smartOwn<uchar4>(width, height);
	std::vector<float> history = std::vector<float>(graphW * runs, NAN); // the digits of the error, for each column of the graph
	Count total = 0;
	double value = 0;
	int run = 0, column = -1;

	void again()
	{
		run++;
		total = 0; value = 0; column = -1;
		inside = std::vector<Count>(1, 0);
		dots = std::vector<float>(side * side, 0.0f);
		for (int c = 0; c < graphW; c++) history[c + graphW * (run % runs)] = NAN;
	}
	void add(Count count)
	{
		addPoints(inside, total, count, run);
		// of many new points, only some are drawn. at first they are large, to see each of them
		const int shown = (int)(count < 20000 ? count : 20000), radius = total < 300 ? 4 : total < 2000 ? 3 : total < 10000 ? 2 : total < 50000 ? 1 : 0;
		smartLaunch(addDots, shown, dots, total, (Count)run, shown, radius);
		total += count;
		value = 4.0 * inside.get(0) / total;

		float *line = &history[graphW * (run % runs)];
		const double off = fabs(value - pi);
		float now = (float)log10(off < 1e-9 ? 1e-9 : off);
		if (now < lowest) now = lowest;
		int next = (int)(log10((double)total) * graphW / mostDigits);
		if (next >= graphW) next = graphW - 1;
		const float before = column >= 0 ? line[column] : now;
		for (int c = column + 1; c <= next; c++) line[c] = before + (now - before) * (c - column) / (next - column);
		line[next] = now;
		column = next;
	}
	void draw()
	{
		lines = history;
		smartLaunch(paint, picture.shape(), dots, lines, picture, run % runs);
		smartLaunch(fade, dots.size(), dots);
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

static void writeLabels(smartWindow &window, const Estimate &e, double perSecond)
{
	char text[64]; // the longest that a label can be
	window.clearLabels();
	snprintf(text, sizeof(text), "pi is about %.8f    %s points", e.value, withSpaces(e.total).c_str());
	window.label(squareX, 12, text);
	snprintf(text, sizeof(text), "off by %.2g, expected: about %.2g", fabs(e.value - pi), spread / sqrt((double)e.total));
	window.label(graphX, 12, text);
	for (int d = 0; d < (int)mostDigits; d += 3)
		window.label(graphX + d * graphW / mostDigits, graphY + graphH + 8, d == 0 ? "1" : d == 3 ? "thousand" : d == 6 ? "million" : d == 9 ? "billion" : "10^12");
	for (int d = (int)lowest; d <= (int)highest; d++)
	{
		if (d < -3) snprintf(text, sizeof(text), "10^%d", d);
		else snprintf(text, sizeof(text), "%.*f", d < 0 ? -d : 0, pow(10, d));
		window.label(graphX - 62, rowOf((float)d) - 6, text);
	}
	window.label(graphX + 10, graphY + graphH - 28, "light: 68 of 100 tries end here");
	snprintf(text, sizeof(text), "points. %s in a second", withSpaces((Count)perSecond).c_str());
	window.label(graphX, graphY + graphH + 32, text);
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
	e.again();
	if (argc > 1)
	{
		for (Count until : {100ull, 3000ull, 100000ull, 10000000ull})
		{
			while (e.total < until) { const Count left = until - e.total, n = e.nextCount(); e.add(n < left ? n : left); e.draw(); }
			char path[1024];
			snprintf(path, sizeof(path), "%s/pi_%llu.png", argv[1], until);
			smartSave(e.picture, path);
			printf("%14s points: %.6f\n", withSpaces(until).c_str(), e.value);
		}
		return 0;
	}

	smartWindow window(width, height, "Smart CUDA pi");
	bool paused = false;
	double perSecond = 0;
	while (window.isOpen())
	{
		if (window.pressed(GLFW_KEY_SPACE)) paused = !paused;
		if (window.pressed(GLFW_KEY_R)) { e.again(); perSecond = 0; }
		if (!paused)
		{
			const Count before = e.total;
			smartTimer timer;
			e.add(e.nextCount()); // it waits for the count
			perSecond += ((e.total - before) / timer.milliseconds() * 1000 - perSecond) * 0.1;
		}
		e.draw();
		writeLabels(window, e, perSecond);
		window.show(e.picture);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
