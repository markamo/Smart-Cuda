// 4000 bodies that pull on each other. In Smart CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "smartCuda_lib/smartCuda_window.h"

// two groups of bodies, which turn and fly towards each other
smartAnywhere void start(int i, int n, float4 &body, float4 &speed)
{
	const float side = i % 2 ? 1.0f : -1.0f, far = 0.05f + 0.35f * sqrtf((float)i / n), angle = i * 2.4f;
	const float fast = sqrtf(0.5f * far) / 0.4f; // enough to stay on a circle
	body = make_float4(side * 0.5f + far * cosf(angle), side * 0.15f + far * sinf(angle), 0.02f * sinf(i * 7.0f), 1.0f / n);
	speed = make_float4(-side * 0.25f - fast * sinf(angle), fast * cosf(angle), 0, 0);
}

int main(int argc, char **argv)
{
	const int n = 4000;
	const float dt = 0.002f;
	auto bodies = smartOwn<float4>(n), speeds = smartOwn<float4>(n);
	smartFor(i, n, bodies, speeds) { start((int)i, n, bodies[i], speeds[i]); };
	smartWindow window(960, 720, "nbody", argc < 2);
	window.camera.yaw = window.camera.pitch = 0; // from the front
	window.camera.zoom = 1.8f;

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		for (int step = 0; step < 5; step++)
		{
			smartFor(i, n, bodies, speeds)
			{
				const float4 me = bodies[i];
				float ax = 0, ay = 0, az = 0;
				for (int j = 0; j < n; j++)
				{
					const float4 other = bodies[j];
					float dx = other.x - me.x, dy = other.y - me.y, dz = other.z - me.z;
					float near = 1 / sqrtf(dx * dx + dy * dy + dz * dz + 0.001f);
					float strength = other.w * near * near * near;
					ax += dx * strength; ay += dy * strength; az += dz * strength;
				}
				speeds[i].x += ax * dt; speeds[i].y += ay * dt; speeds[i].z += az * dt;
			};
			smartFor(i, n, bodies, speeds)
			{
				bodies[i].x += speeds[i].x * dt; bodies[i].y += speeds[i].y * dt; bodies[i].z += speeds[i].z * dt;
			};
		}

		window.showPoints(bodies, 0.006f); // in 3D: drag to turn, scroll to zoom
	}
	if (argc > 1) window.savePicture(argv[1]);
	return 0;
}
