// Two waves on water. y += a * x adds them. In plain CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <cmath>
#include <utility>

// a wave that spreads from the point (x, y)
__device__ float ring(float i, float j, float x, float y, float time)
{
	return cosf(0.2f * sqrtf((i - x) * (i - x) + (j - y) * (j - y)) - 5 * time);
}

__global__ void rings(float *a, int w, int h, float x, float y, float time)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	int j = threadIdx.y + blockIdx.y * blockDim.y;
	if (i < w && j < h) a[i + w * j] = ring(i, j, x, y, time);
}

__global__ void add(float a, const float *x, float *y, int n)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) y[i] += a * x[i];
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
	const int all = (n + 255) / 256;
	float *x, *y;
	CHECK(cudaMalloc(&x, n * sizeof(float)));
	CHECK(cudaMalloc(&y, n * sizeof(float)));
	PictureWindow window(w, h, "add", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;

		rings<<<blocks, threads>>>(x, w, h, 200.0f, 240.0f, time);
		rings<<<blocks, threads>>>(y, w, h, 440.0f, 240.0f, time);
		add<<<all, 256>>>(1.0f, x, y, n);

		uchar4 *picture = window.begin();
		colors<<<all, 256>>>(y, picture, n, -2.0f, 2.0f);
		CHECK(cudaGetLastError());
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	CHECK(cudaFree(x));
	CHECK(cudaFree(y));
	return 0;
}
