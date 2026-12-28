// Two waves on water. y += a * x adds them. In Smart CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "smartCuda_lib/smartCuda_window.h"

// a wave that spreads from the point (x, y)
smartAnywhere float ring(float i, float j, float x, float y, float time)
{
	return cosf(0.2f * sqrtf((i - x) * (i - x) + (j - y) * (j - y)) - 5 * time);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	auto x = smartOwn<float>(w, h), y = smartOwn<float>(w, h);
	smartWindow window(960, 720, "add", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;

		smartFor2D(i, j, w, h, x, y)
		{
			x(i, j) = ring(i, j, 200, 240, time);
			y(i, j) = ring(i, j, 440, 240, time);
		};
		const float a = 1;
		smartFor(i, n, x, y) { y[i] += a * x[i]; };

		window.show(y, -2, 2);
	}
	if (argc > 1) window.savePicture(argv[1]);
	return 0;
}
