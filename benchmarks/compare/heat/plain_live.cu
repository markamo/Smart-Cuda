// A flame moves over a metal plate, and the heat spreads. In plain CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <cmath>
#include <utility>

__global__ void burn(float *plate, int w, int h, float x, float y)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	int j = threadIdx.y + blockIdx.y * blockDim.y;
	if (i < w && j < h && (i - x) * (i - x) + (j - y) * (j - y) < 100) plate[i + w * j] = 1;
}

__global__ void spread(const float *now, float *next, int w, int h)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	int j = threadIdx.y + blockIdx.y * blockDim.y;
	if (i < 1 || j < 1 || i >= w - 1 || j >= h - 1) return;
	next[i + w * j] = 0.25f * (now[i - 1 + w * j] + now[i + 1 + w * j] + now[i + w * (j - 1)] + now[i + w * (j + 1)]);
}

__global__ void colors(const float *a, uchar4 *picture, int n, float low, float high)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) picture[i] = heatColor(a[i], low, high);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	const dim3 threads(16, 16), blocks((w + 15) / 16, (h + 15) / 16);
	float *now, *next;
	CHECK(cudaMalloc(&now, n * sizeof(float)));
	CHECK(cudaMalloc(&next, n * sizeof(float)));
	CHECK(cudaMemset(now, 0, n * sizeof(float)));
	CHECK(cudaMemset(next, 0, n * sizeof(float)));
	PictureWindow window(w, h, "heat", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;

		burn<<<blocks, threads>>>(now, w, h, 320 + 200 * cosf(time), 240 + 150 * sinf(time));
		for (int step = 0; step < 20; step++)
		{
			spread<<<blocks, threads>>>(now, next, w, h);
			std::swap(now, next);
		}

		uchar4 *picture = window.begin();
		colors<<<(n + 255) / 256, 256>>>(now, picture, n, 0.0f, 1.0f);
		CHECK(cudaGetLastError());
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	CHECK(cudaFree(now));
	CHECK(cudaFree(next));
	return 0;
}
