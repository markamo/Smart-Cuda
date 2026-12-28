// Waves from two stones in a pond, as a map with contours, axes and labels.
//
//     contoursExample                  live. space switches between contours and colors
//     contoursExample pond.png         saves the window as a picture
#include "smartCuda_lib/smartCuda_window.h"

smartCompute waves(smartView<float, smartWrite> height, float time)
{
	smartSize i = smartX(), j = smartY();
	if (i >= height.sizeX() || j >= height.sizeY()) return;
	float x = i * 0.1f, y = j * 0.1f; // meters
	float a = sqrtf((x - 5) * (x - 5) + (y - 4) * (y - 4)), b = sqrtf((x - 14) * (x - 14) + (y - 7) * (y - 7));
	height(i, j) = 3 * sinf(1.6f * a - time) / (1 + 0.4f * a) + 3 * sinf(1.6f * b - time) / (1 + 0.4f * b);
}

int main(int argc, char **argv)
try
{
	auto height = smartOwn<float>(200, 120);
	smartWindow window(1000, 640, "Smart CUDA contours", argc < 2);
	window.axes("east (m)", "north to south (m)", 0, 20, 0, 12);
	window.label(50, 40, "first stone");
	window.label(140, 70, "second stone");
	bool contours = true;
	for (float time = 0; window.isOpen(); time += 0.04f)
	{
		if (window.pressed(GLFW_KEY_SPACE)) contours = !contours;
		smartLaunch(waves, height.shape(), height, time);
		if (contours) window.showContours(height, 8, -4, 4);
		else window.show(height, -4, 4);
		if (argc > 1) { window.saveWindow(argv[1]); break; }
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
