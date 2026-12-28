// Tutorial 5: 3D. See 5_scene.md
//     tutorialScene                    live. drag to turn, scroll to zoom, 1 to 5 choose what is shown
//     tutorialScene pictures           saves all 5 to a folder, without a window
#include "smartCuda_lib/smartCuda_window.h"
#include <string>

// a ring, as 3D data: high near the ring, low far from it
smartCompute ring(smartView<float, smartWrite> cloud)
{
	smartSize i = smartX(), j = smartY(), k = smartZ();
	if (i >= cloud.sizeX() || j >= cloud.sizeY() || k >= cloud.sizeZ()) return;
	float x = (i + 0.5f) / cloud.sizeX() * 2 - 1, y = (j + 0.5f) / cloud.sizeY() * 2 - 1, z = (k + 0.5f) / cloud.sizeZ() * 2 - 1;
	float out = sqrtf(x * x + z * z) - 0.6f;
	cloud(i, j, k) = expf(-(out * out + y * y) * 25);
}

// a spring, as points
smartCompute spring(smartView<float3, smartWrite> points, smartView<float, smartWrite> values)
{
	smartSize i = smartX();
	if (i >= points.size()) return;
	float t = (float)i / points.size(), angle = t * 40;
	points[i] = make_float3(0.6f * cosf(angle), t * 1.6f - 0.8f, 0.6f * sinf(angle));
	values[i] = t;
}

int main(int argc, char **argv)
{
	auto cloud = smartOwn<float>(48, 48, 48);
	smartLaunch(ring, cloud.shape(), cloud);
	auto points = smartOwn<float3>(1000);
	auto values = smartOwn<float>(1000);
	smartLaunch(spring, points.size(), points, values);

	if (argc > 1) // no window needed
	{
		std::string folder = argv[1];
		smartCamera camera;
		smartSave(smartDrawVolume(cloud, 480, 480, camera, smartGlow), (folder + "/scene_1.png").c_str());
		smartSave(smartDrawVolume(cloud, 480, 480, camera, smartSurface, 0.5f), (folder + "/scene_2.png").c_str());
		smartSave(smartDrawVolume(cloud, 480, 480, camera, smartVoxels, 0.5f), (folder + "/scene_3.png").c_str());
		smartSave(smartDrawPoints(points, values, 480, 480, camera, 0.02f), (folder + "/scene_4.png").c_str());
		smartSave(smartDrawBalls(points, values, 480, 480, camera, 0.04f), (folder + "/scene_5.png").c_str());
		return 0;
	}

	smartWindow window(900, 800, "3D");
	window.axes3D("x", "y", "z", -1, 1, -1, 1, -1, 1);
	for (int what = 1; window.isOpen();)
	{
		for (int k = 1; k <= 5; k++) if (window.pressed('0' + k)) what = k;
		if (what == 1) window.showVolume(cloud, smartGlow);
		if (what == 2) window.showVolume(cloud, smartSurface, 0.5f);
		if (what == 3) window.showVolume(cloud, smartVoxels, 0.5f);
		if (what == 4) window.showPoints(points, values, 0.02f);
		if (what == 5) window.showBalls(points, values, 0.04f);
	}
}
