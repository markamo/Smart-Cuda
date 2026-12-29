// Waves from two stones in a pond, as a map with contours in meters, and as a line across it.
//
//     contoursExample                  live. a click on a name switches it off and on
//     contoursExample pond.png         saves a picture, without a window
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
	std::vector<float> east(200);
	for (int i = 0; i < 200; i++) east[i] = i * 0.1f;
	smartPage page(1, 2);
	page[0].title("Two stones in a pond").axes("east (m)", "north to south (m)", 0, 20, 0, 12)
		.image(height, "height (cm)", smartHeat, -4, 4).contours(height, 8, "contours", smartHeat, -4, 4)
		.note(50, 40, "first stone").note(140, 70, "second stone");
	page[1].title("From west to east, 5.5 m from the north").axes("east (m)", "height (cm)").rangeY(-4, 4)
		.line(east, height.slice(55, 1), "height"); // a slice is the same memory: always the newest values

	if (argc > 1)
	{
		smartLaunch(waves, height.shape(), height, 0.0f);
		smartSave(page, argv[1], 900, 1000);
		return 0;
	}

	smartWindow window(900, 1000, "Smart CUDA contours");
	for (float time = 0; window.isOpen(); time += 0.04f)
	{
		smartLaunch(waves, height.shape(), height, time);
		window.show(page);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
