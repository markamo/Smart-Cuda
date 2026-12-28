// Random values above a level that goes up and down, sorted from dark to bright. In Smart CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "smartCuda_lib/smartCuda_window.h"
#include "smartCuda_lib/smartCuda_algorithms.h"

// a random number from 0 to 1, from its position
smartAnywhere float randomAt(unsigned int i)
{
	unsigned int v = i * 374761393u + 1;
	v = (v ^ (v >> 15)) * 2246822519u;
	v = (v ^ (v >> 13)) * 3266489917u;
	return ((v ^ (v >> 16)) >> 8) / 16777216.0f;
}

struct Above
{
	float level;
	smartAnywhere bool operator()(float v) const { return v > level; }
};

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	auto in = smartOwn<float>(n), shown = smartOwn<float>(w, h);
	smartFor(i, n, in) { in[i] = randomAt((unsigned int)i); };
	smartWindow window(960, 720, "sort", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;
		const float level = 0.5f - 0.4f * cosf(time);
		auto out = smartFilter(in, Above{level});
		smartSort(out);

		smartFor(i, n, out, shown) { shown[i] = i < out.size() ? out[i] : 0; }; // the rest stays dark
		window.show(shown, 0, 1);
	}
	if (argc > 1) window.savePicture(argv[1]);
	return 0;
}
