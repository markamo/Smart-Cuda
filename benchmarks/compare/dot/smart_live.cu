// How alike are two patterns? The sum of x * y tells. It is largest when they lie on top of each other. In Smart CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "smartCuda_lib/smartCuda_window.h"
#include "smartCuda_lib/smartCuda_algorithms.h"

// a wave that spreads from the point (x, y)
smartAnywhere float ring(float i, float j, float x, float y, float time)
{
	return cosf(0.2f * sqrtf((i - x) * (i - x) + (j - y) * (j - y)) - 5 * time);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	auto x = smartOwn<float>(w, h), y = smartOwn<float>(w, h), each = smartOwn<float>(w, h);
	smartWindow window(960, 720, "dot", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;
		const float moved = 320 + 60 * sinf(time);
		smartFor2D(i, j, w, h, x, y)
		{
			x(i, j) = ring(i, j, 320, 240, 0);
			y(i, j) = ring(i, j, moved, 240, 0);
		};
		smartFor(i, n, x, y, each) { each[i] = x[i] * y[i]; };
		const double total = smartSum(each);

		char text[50];
		snprintf(text, sizeof(text), "alike: %.3f", total / n);
		window.label(text);
		window.show(each, -1, 1);
	}
	if (argc > 1) window.savePicture(argv[1]);
	return 0;
}
