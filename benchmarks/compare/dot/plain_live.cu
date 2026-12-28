// How alike are two patterns? The sum of x * y tells. It is largest when they lie on top of each other. In plain CUDA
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

__global__ void multiply(const float *x, const float *y, float *each, int n)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) each[i] = x[i] * y[i];
}

// each thread adds up its share. the CPU adds the shares
__global__ void sum(const float *a, int n, double *shares)
{
	int t = threadIdx.x + blockIdx.x * blockDim.x, threads = gridDim.x * blockDim.x;
	double sum = 0;
	for (int i = t; i < n; i += threads) sum += a[i];
	shares[t] = sum;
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
	float *x, *y, *each;
	double *gshares;
	std::vector<double> shares(16 * 256);
	CHECK(cudaMalloc(&x, n * sizeof(float)));
	CHECK(cudaMalloc(&y, n * sizeof(float)));
	CHECK(cudaMalloc(&each, n * sizeof(float)));
	CHECK(cudaMalloc(&gshares, shares.size() * sizeof(double)));
	PictureWindow window(w, h, "dot", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;

		rings<<<blocks, threads>>>(x, w, h, 320.0f, 240.0f, 0.0f);
		rings<<<blocks, threads>>>(y, w, h, 320 + 60 * sinf(time), 240.0f, 0.0f);
		multiply<<<all, 256>>>(x, y, each, n);
		sum<<<16, 256>>>(each, n, gshares);
		CHECK(cudaMemcpy(shares.data(), gshares, shares.size() * sizeof(double), cudaMemcpyDeviceToHost));
		double total = 0;
		for (double s : shares) total += s;

		char text[50];
		snprintf(text, sizeof(text), "alike: %.3f", total / n);
		window.label(text);
		uchar4 *picture = window.begin();
		colors<<<all, 256>>>(each, picture, n, -1.0f, 1.0f);
		CHECK(cudaGetLastError());
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	CHECK(cudaFree(x));
	CHECK(cudaFree(y));
	CHECK(cudaFree(each));
	CHECK(cudaFree(gshares));
	return 0;
}
