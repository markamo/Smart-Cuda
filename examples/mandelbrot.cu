// The Mandelbrot set, computed again for every frame.
//
//     mandelbrotExample                live. hold the left mouse button to fly there, scroll to zoom, R starts again
//     mandelbrotExample pictures       saves 4 pictures to a folder, each one deeper
//     mandelbrotExample benchmark      a normal loop, all CPU cores and the GPU, with the same code for a pixel
#include "smartCuda_lib/smartCuda_window.h"

struct Place { double x, y, size; int rounds; }; // the middle, the width, and when to give up

// how many rounds until the point escapes, or -1 if it does not
smartAnywhere float escape(double cx, double cy, int rounds)
{
	double x = 0, y = 0;
	for (int r = 0; r < rounds; r++)
	{
		double xx = x * x, yy = y * y;
		if (xx + yy > 256) return r + 1 - log2f(0.5f * log2f((float)(xx + yy))); // with a fraction, for smooth colors
		y = 2 * x * y + cy;
		x = xx - yy + cx;
	}
	return -1;
}
smartAnywhere float escapeAt(smartSize i, smartSize j, smartSize w, smartSize h, Place p)
{
	return escape(p.x + (i + 0.5 - w * 0.5) * p.size / w, p.y + (j + 0.5 - h * 0.5) * p.size / w, p.rounds);
}

smartCompute mandelbrot(smartView<float, smartWrite> rounds, Place place)
{
	smartSize i = smartX(), j = smartY();
	if (i < rounds.sizeX() && j < rounds.sizeY()) rounds(i, j) = escapeAt(i, j, rounds.sizeX(), rounds.sizeY(), place);
}

smartCompute paint(smartView<float> rounds, smartView<uchar4, smartWrite> picture)
{
	smartSize i = smartX();
	if (i >= rounds.size()) return;
	float r = rounds[i], t = 0.35f * sqrtf(r < 0 ? 0 : r);
	picture[i] = r < 0 ? make_uchar4(0, 0, 0, 255) : make_uchar4((unsigned char)(127.5f - 127.5f * cosf(t)),
		(unsigned char)(127.5f - 127.5f * cosf(t * 0.9f + 0.4f)), (unsigned char)(127.5f - 127.5f * cosf(t * 0.8f + 1.2f)), 255);
}

const double startSize = 3.6;
static Place placeAt(double x, double y, double size) { return Place{x, y, size, (int)(200 + 70 * log2(startSize / size + 1))}; }

static int benchmark()
{
	const int w = 600, h = 400;
	const Place place = placeAt(-0.743643887037151, 0.131825904205330, 0.01);
	std::vector<float> one(w * h), all(w * h);
	auto gpu = smartOwn<float>(w, h);
	smartBenchmark bench("Mandelbrot, 600 x 400", 5);
	bench.add("for, one core", [&] { for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) one[i + w * j] = escapeAt(i, j, w, h, place); });
	bench.add("smartForOn, all cores", [&] { smartForOn(smartCores, i, w * h, all) { all[i] = escapeAt(i % w, i / w, w, h, place); }; });
	bench.add("smartLaunch", [&] { smartLaunch(mandelbrot, gpu.shape(), gpu, place); });
	bench.run();
	bench.print();
	std::vector<float> result = gpu.toVector();
	int different = 0;
	for (int i = 0; i < w * h; i++) different += fabsf(result[i] - one[i]) > 0.01f;
	// the GPU rounds x * y + z once and most CPUs twice. near the edge of the set, the smallest difference grows
	printf("  %.3f %% of the pixels are not the same on the GPU and one core\n", 100.0 * different / (w * h));
	return all == one && different < w * h / 100 ? 0 : 1;
}

int main(int argc, char **argv)
try
{
	if (argc > 1 && strcmp(argv[1], "benchmark") == 0) return benchmark();
	const int w = 960, h = 640;
	auto rounds = smartOwn<float>(w, h);
	auto picture = smartOwn<uchar4>(w, h);

	if (argc > 1)
	{
		for (int k = 0; k < 4; k++)
		{
			const double size = startSize * pow(0.05, k);
			smartLaunch(mandelbrot, rounds.shape(), rounds, k == 0 ? placeAt(-0.6, 0, size) : placeAt(-0.743643887037151, 0.131825904205330, size));
			smartLaunch(paint, rounds.size(), rounds, picture);
			char path[1024];
			snprintf(path, sizeof(path), "%s/mandelbrot_%d.png", argv[1], k);
			smartSave(picture, path);
		}
		return 0;
	}

	smartWindow window(w, h, "Smart CUDA Mandelbrot");
	double x = -0.6, y = 0, size = startSize;
	while (window.isOpen())
	{
		if (window.pressed(GLFW_KEY_R)) { x = -0.6; y = 0; size = startSize; }
		smartSize i, j;
		if (window.mouse(i, j))
		{
			x += (i - w / 2) * size / w * 0.05; // the place under the mouse moves to the middle
			y += (j - h / 2) * size / w * 0.05;
			size *= 0.97;
		}
		size *= pow(0.9, window.scroll());
		if (size < 1e-12) size = 1e-12; // a double has no more digits
		if (size > 8) size = 8;
		const Place place = placeAt(x, y, size);
		smartTimer timer;
		smartLaunch(mandelbrot, rounds.shape(), rounds, place);
		smartLaunch(paint, rounds.size(), rounds, picture);
		char text[100];
		snprintf(text, sizeof(text), "%.3g times larger\n%d rounds, %.1f ms", startSize / size, place.rounds, timer.milliseconds());
		window.label(text);
		window.show(picture);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
