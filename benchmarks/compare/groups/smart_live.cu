// A mosaic. Every tile gets the mean of its pixels. In Smart CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "smartCuda_lib/smartCuda_window.h"

// a wave that spreads from the point (x, y)
smartAnywhere float ring(float i, float j, float x, float y, float time)
{
	return cosf(0.2f * sqrtf((i - x) * (i - x) + (j - y) * (j - y)) - 5 * time);
}

smartCompute collect(smartView<int> tile, smartView<float> value, smartView<float, smartWrite> sum, smartView<int, smartWrite> count)
{
	smartSize i = smartX();
	if (i >= tile.size()) return;
	atomicAdd(&sum[tile[i]], value[i]);
	atomicAdd(&count[tile[i]], 1);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	const int tiles = (w / 16) * (h / 16);
	auto tile = smartOwn<int>(w, h);
	auto value = smartOwn<float>(w, h);
	smartFor2D(i, j, w, h, tile) { tile(i, j) = (int)(i / 16 + w / 16 * (j / 16)); };
	smartWindow window(960, 720, "groups", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;

		smartFor2D(i, j, w, h, value) { value(i, j) = ring(i, j, 320, 240, time); };
		auto sum = smartOwn<float>(tiles); // new memory is 0
		auto count = smartOwn<int>(tiles);
		smartLaunch(collect, n, tile, value, sum, count);

		smartFor(i, n, tile, value, sum, count) { value[i] = sum[tile[i]] / count[tile[i]]; };
		window.show(value, -1, 1);
	}
	if (argc > 1) window.savePicture(argv[1]);
	return 0;
}
