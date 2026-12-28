// 4000 bodies that pull on each other. In plain CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <cmath>
#include <utility>

// two groups of bodies, which turn and fly towards each other
__device__ void start(int i, int n, float4 &body, float4 &speed)
{
	const float side = i % 2 ? 1.0f : -1.0f, far = 0.05f + 0.35f * sqrtf((float)i / n), angle = i * 2.4f;
	const float fast = sqrtf(0.5f * far) / 0.4f; // enough to stay on a circle
	body = make_float4(side * 0.5f + far * cosf(angle), side * 0.15f + far * sinf(angle), 0.02f * sinf(i * 7.0f), 1.0f / n);
	speed = make_float4(-side * 0.25f - fast * sinf(angle), fast * cosf(angle), 0, 0);
}

__global__ void startAll(float4 *bodies, float4 *speeds, int n)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) start(i, n, bodies[i], speeds[i]);
}

__global__ void pull(const float4 *bodies, float4 *speeds, int n, float dt)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n) return;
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
}

__global__ void move(float4 *bodies, const float4 *speeds, int n, float dt)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n) return;
	bodies[i].x += speeds[i].x * dt; bodies[i].y += speeds[i].y * dt; bodies[i].z += speeds[i].z * dt;
}

// every body adds light to the pixels around it
__global__ void addLight(const float4 *bodies, int n, int *light, int w, int h)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n) return;
	const float x = w / 2 + bodies[i].x * h / 2, y = h / 2 - bodies[i].y * h / 2; // seen from the front
	for (int q = (int)y - 1; q <= (int)y + 1; q++)
		for (int p = (int)x - 1; p <= (int)x + 1; p++)
			if (p >= 0 && q >= 0 && p < w && q < h) atomicAdd(&light[p + w * q], p == (int)x && q == (int)y ? 4 : 1);
}

__global__ void colors(const int *light, uchar4 *picture, int n)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) picture[i] = heatColor(1 - expf(-0.2f * light[i]), 0, 1);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	const int count = 4000, groups = (count + 255) / 256;
	const float dt = 0.002f;
	float4 *bodies, *speeds;
	int *light;
	CHECK(cudaMalloc(&bodies, count * sizeof(float4)));
	CHECK(cudaMalloc(&speeds, count * sizeof(float4)));
	CHECK(cudaMalloc(&light, n * sizeof(int)));
	startAll<<<groups, 256>>>(bodies, speeds, count);
	PictureWindow window(w, h, "nbody", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		for (int step = 0; step < 5; step++)
		{
			pull<<<groups, 256>>>(bodies, speeds, count, dt);
			move<<<groups, 256>>>(bodies, speeds, count, dt);
		}

		uchar4 *picture = window.begin();
		CHECK(cudaMemset(light, 0, n * sizeof(int)));
		addLight<<<groups, 256>>>(bodies, count, light, w, h);
		colors<<<(n + 255) / 256, 256>>>(light, picture, n);
		CHECK(cudaGetLastError());
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	CHECK(cudaFree(bodies));
	CHECK(cudaFree(speeds));
	CHECK(cudaFree(light));
	return 0;
}
