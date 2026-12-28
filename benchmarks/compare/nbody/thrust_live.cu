// 4000 bodies that pull on each other. In Thrust
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/tabulate.h>
#include <thrust/fill.h>
#include <thrust/transform.h>
#include <cmath>

// two groups of bodies, which turn and fly towards each other
__device__ void start(int i, int n, float4 &body, float4 &speed)
{
	const float side = i % 2 ? 1.0f : -1.0f, far = 0.05f + 0.35f * sqrtf((float)i / n), angle = i * 2.4f;
	const float fast = sqrtf(0.5f * far) / 0.4f; // enough to stay on a circle
	body = make_float4(side * 0.5f + far * cosf(angle), side * 0.15f + far * sinf(angle), 0.02f * sinf(i * 7.0f), 1.0f / n);
	speed = make_float4(-side * 0.25f - fast * sinf(angle), fast * cosf(angle), 0, 0);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	const int count = 4000;
	const float dt = 0.002f;
	thrust::device_vector<float4> gbodies(count), gspeeds(count);
	thrust::device_vector<int> glight(n);
	float4 *bodies = gbodies.data().get(), *speeds = gspeeds.data().get(); // for the functions below
	int *light = glight.data().get();
	thrust::counting_iterator<int> first(0);
	thrust::for_each_n(thrust::device, first, count, [=] __device__ (int i) { start(i, count, bodies[i], speeds[i]); });
	PictureWindow window(w, h, "nbody", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		for (int step = 0; step < 5; step++)
		{
			thrust::for_each_n(thrust::device, first, count, [=] __device__ (int i)
			{
				const float4 me = bodies[i];
				float ax = 0, ay = 0, az = 0;
				for (int j = 0; j < count; j++)
				{
					const float4 other = bodies[j];
					float dx = other.x - me.x, dy = other.y - me.y, dz = other.z - me.z;
					float near = 1 / sqrtf(dx * dx + dy * dy + dz * dz + 0.001f);
					float strength = other.w * near * near * near;
					ax += dx * strength; ay += dy * strength; az += dz * strength;
				}
				speeds[i].x += ax * dt; speeds[i].y += ay * dt; speeds[i].z += az * dt;
			});
			thrust::for_each_n(thrust::device, first, count, [=] __device__ (int i)
			{
				bodies[i].x += speeds[i].x * dt; bodies[i].y += speeds[i].y * dt; bodies[i].z += speeds[i].z * dt;
			});
		}

		uchar4 *picture = window.begin();
		thrust::fill(glight.begin(), glight.end(), 0);
		thrust::for_each_n(thrust::device, first, count, [=] __device__ (int i) // every body adds light to the pixels around it
		{
			const float x = w / 2 + bodies[i].x * h / 2, y = h / 2 - bodies[i].y * h / 2; // seen from the front
			for (int q = (int)y - 1; q <= (int)y + 1; q++)
				for (int p = (int)x - 1; p <= (int)x + 1; p++)
					if (p >= 0 && q >= 0 && p < w && q < h) atomicAdd(&light[p + w * q], p == (int)x && q == (int)y ? 4 : 1);
		});
		thrust::transform(thrust::device, glight.begin(), glight.end(), picture, [=] __device__ (int v) { return heatColor(1 - expf(-0.2f * v), 0, 1); });
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	return 0;
}
