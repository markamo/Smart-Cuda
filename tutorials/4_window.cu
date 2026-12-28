// Tutorial 4: a live window. See 4_window.md
//     tutorialWindow                   live
//     tutorialWindow ripple.png        saves a picture without showing a window
#include "smartCuda_lib/smartCuda_window.h"

// a ripple: the height of the water at every place
smartCompute ripple(smartView<float, smartWrite> water, float x0, float y0, float time)
{
	smartSize i = smartX(), j = smartY();
	if (i >= water.sizeX() || j >= water.sizeY()) return;
	float x = i - x0, y = j - y0;
	water(i, j) = sinf(sqrtf(x * x + y * y) * 0.2f - time);
}

int main(int argc, char **argv)
{
	auto water = smartOwn<float>(200, 200);
	smartWindow window(800, 800, "ripple", argc < 2);
	window.axes("x (cm)", "y (cm)", 0, 20, 0, 20);
	smartSize x = 100, y = 100;
	bool contours = false;

	for (float time = 0; window.isOpen(); time += 0.05f)
	{
		window.mouse(x, y);                                                // moves the middle while the button is held
		if (window.pressed(GLFW_KEY_SPACE)) contours = !contours;

		smartLaunch(ripple, water.shape(), water, (float)x, (float)y, time); // 1. compute

		window.clearLabels();
		window.label((float)x, (float)y, "drop");                          // 2. show
		if (contours) window.showContours(water, 6, -1, 1);
		else window.show(water, -1, 1);

		if (argc > 1) { window.saveWindow(argv[1]); break; }
	}
}
