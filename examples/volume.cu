// Drops of liquid that move and melt together, in 3D, in three styles side by side.
//
//     volumeExample                    live. drag to turn, scroll to zoom, H shows all keys. up and down change the level
//     volumeExample drops.png          saves a picture, without a window
#include "smartCuda_lib/smartCuda_window.h"

// how much liquid there is at each place
smartCompute drops(smartView<float, smartWrite> liquid, float time)
{
	smartSize i = smartX(), j = smartY(), k = smartZ();
	if (i >= liquid.sizeX() || j >= liquid.sizeY() || k >= liquid.sizeZ()) return;
	float x = 2.0f * i / liquid.sizeX() - 1, y = 2.0f * j / liquid.sizeY() - 1, z = 2.0f * k / liquid.sizeZ() - 1;
	float sum = 0;
	for (int d = 0; d < 9; d++)
	{
		float dx = x - 0.6f * sinf(time * (0.5f + 0.07f * d) + d * 2.1f);
		float dy = y - 0.6f * cosf(time * (0.4f + 0.05f * d) + d * 1.3f);
		float dz = z - 0.6f * sinf(time * (0.3f + 0.06f * d) + d * 3.7f);
		sum += expf(-(dx * dx + dy * dy + dz * dz) * (14 + 2 * d));
	}
	liquid(i, j, k) = sum;
}

int main(int argc, char **argv)
try
{
	auto liquid = smartOwn<float>(96, 96, 96), coarse = smartOwn<float>(32, 32, 32); // larger cubes are easier to see
	float level = 0.45f;
	smartPage page(3, 1);
	page[0].title("Glow").volume(liquid, smartGlow, NAN, "glow", 0, 1.2f);
	page[2].title("Voxels");
	auto show = [&](float time)
	{
		smartLaunch(drops, liquid.shape(), liquid, time);
		smartLaunch(drops, coarse.shape(), coarse, time);
		char text[64];
		snprintf(text, sizeof(text), "Surface, level %.2f", level);
		page[1].title(text).volume(liquid, smartSurface, level, "surface", 0, 1.2f);
		page[2].volume(coarse, smartVoxels, level, "voxels", 0, 1.2f);
	};

	if (argc > 1)
	{
		show(2);
		smartSave(page, argv[1], 1500, 560);
		return 0;
	}

	smartWindow window(1500, 560, "Smart CUDA volume");
	for (float time = 0; window.isOpen(); time += 0.02f)
	{
		if (window.pressed(GLFW_KEY_UP) && level < 1.1f) level += 0.05f;
		if (window.pressed(GLFW_KEY_DOWN) && level > 0.1f) level -= 0.05f;
		show(time);
		window.show(page);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
