// Drops of liquid that move and melt together, in 3D, in three styles.
//
//     volumeExample                    live. drag to turn, scroll to zoom. 1, 2 and 3 choose the style, up and down the level
//     volumeExample pictures           saves a picture of each style to a folder, without a window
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
	auto fine = smartOwn<float>(96, 96, 96), coarse = smartOwn<float>(32, 32, 32);
	const char *names[3] = {"glow", "surface", "voxels"};
	const smartVolumeStyle styles[3] = {smartGlow, smartSurface, smartVoxels};
	float level = 0.45f;

	if (argc > 1)
	{
		smartLaunch(drops, fine.shape(), fine, 2.0f);
		smartLaunch(drops, coarse.shape(), coarse, 2.0f);
		for (int s = 0; s < 3; s++)
		{
			char path[1024];
			snprintf(path, sizeof(path), "%s/volume_%s.png", argv[1], names[s]);
			smartSave(smartDrawVolume(s == 2 ? coarse : fine, 640, 480, smartCamera(), styles[s], level, 0, 1.2f), path);
		}
		return 0;
	}

	smartWindow window(900, 800, "Smart CUDA volume");
	window.axes3D("x", "y", "z", -1, 1, -1, 1, -1, 1);
	int style = 1;
	for (float time = 0; window.isOpen(); time += 0.02f)
	{
		for (int s = 0; s < 3; s++) if (window.pressed(GLFW_KEY_1 + s)) style = s;
		if (window.pressed(GLFW_KEY_UP)) level += 0.05f;
		if (window.pressed(GLFW_KEY_DOWN) && level > 0.1f) level -= 0.05f;
		auto &liquid = style == 2 ? coarse : fine; // larger cubes are easier to see
		smartLaunch(drops, liquid.shape(), liquid, time);
		char text[64];
		snprintf(text, sizeof(text), "%s, level %.2f", names[style], level);
		window.label(text);
		window.showVolume(liquid, styles[style], level, 0, 1.2f);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
