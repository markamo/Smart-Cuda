#include "smartCuda_lib/smartCuda_030.h"

int main()
{
	const int w = 640, h = 480;
	std::vector<float> image(w * h, 1.0f), out(w * h);
	smartFor(k, w * h, image, out)
	{
		int i = k % w, j = k / w;
		if (i < 1 || j < 1 || i >= w - 1 || j >= h - 1) return;
		out[k] = (image[k - 1] + image[k + 1] + image[k - w] + image[k + w]) / 4;
	};
	printf("%g %g\n", out[0], out[1 + w]);
}
