// A flame moves over a metal plate, and the heat spreads. In Smart CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "smartCuda_lib/smartCuda_window.h"

smartCompute spread(smartView<float> now, smartView<float, smartWrite> next)
{
	smartSize i = smartX(), j = smartY();
	if (i < 1 || j < 1 || i >= now.sizeX() - 1 || j >= now.sizeY() - 1) return;
	next(i, j) = 0.25f * (now(i - 1, j) + now(i + 1, j) + now(i, j - 1) + now(i, j + 1));
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480;
	auto now = smartOwn<float>(w, h), next = smartOwn<float>(w, h);
	smartWindow window(960, 720, "heat", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;
		const float x = 320 + 200 * cosf(time), y = 240 + 150 * sinf(time);
		smartFor2D(i, j, w, h, now) { if ((i - x) * (i - x) + (j - y) * (j - y) < 100) now(i, j) = 1; };
		for (int step = 0; step < 20; step++)
		{
			smartLaunch(spread, now.shape(), now, next);
			swap(now, next);
		}

		window.show(now, 0, 1);
	}
	if (argc > 1) window.savePicture(argv[1]);
	return 0;
}
