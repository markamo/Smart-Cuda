#include "smartCuda_lib/smartCuda_030.h"

smartCompute blur(smartView<float> in, smartView<float, smartWrite> out)
{
	smartSize i = smartX(), j = smartY();
	if (i < 1 || j < 1 || i >= in.sizeX() - 1 || j >= in.sizeY() - 1) return;
	out(i, j) = (in(i - 1, j) + in(i + 1, j) + in(i, j - 1) + in(i, j + 1)) / 4;
}

int main()
{
	std::vector<float> image(640 * 480, 1.0f);
	auto in = smartOwn<float>(640, 480), out = smartOwn<float>(640, 480);
	in = image;
	smartLaunch(blur, in.shape(), in, out);
	image = out.toVector();
	printf("%g %g\n", image[0], image[641]);
}
