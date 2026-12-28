// Random values above a level that goes up and down, sorted from dark to bright. In plain CUDA
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <cmath>
#include <utility>

// a random number from 0 to 1, from its position
__device__ float randomAt(unsigned int i)
{
	unsigned int v = i * 374761393u + 1;
	v = (v ^ (v >> 15)) * 2246822519u;
	v = (v ^ (v >> 13)) * 3266489917u;
	return ((v ^ (v >> 16)) >> 8) / 16777216.0f;
}

__global__ void makeValues(float *a, int n)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) a[i] = randomAt(i);
}

__global__ void fill(float *a, int n, float value)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) a[i] = value;
}

// the order does not matter yet, so every thread takes the next free place
__global__ void filter(const float *in, int n, float level, float *out, int *count)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n && in[i] > level) out[atomicAdd(count, 1)] = in[i];
}

// one pass of a bitonic sort, for a size that is a power of 2
__global__ void sortPass(float *a, int size, int group, int distance)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= size / 2) return;
	int low = i / distance * distance * 2 + i % distance, high = low + distance;
	bool up = (low / group) % 2 == 0;
	float x = a[low], y = a[high];
	if ((x > y) == up) { a[low] = y; a[high] = x; }
}

// the places behind the last value stay dark
__global__ void colors(const float *a, uchar4 *picture, int n, int count)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < n) picture[i] = heatColor(i < count ? a[i] : 0, 0, 1);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	const int all = (n + 255) / 256;
	int size = 1;
	while (size < n) size *= 2;
	float *in, *out;
	int *gcount, count;
	CHECK(cudaMalloc(&in, n * sizeof(float)));
	CHECK(cudaMalloc(&out, size * sizeof(float)));
	CHECK(cudaMalloc(&gcount, sizeof(int)));
	makeValues<<<all, 256>>>(in, n);
	PictureWindow window(w, h, "sort", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;
		const float level = 0.5f - 0.4f * cosf(time);
		CHECK(cudaMemset(gcount, 0, sizeof(int)));
		fill<<<(size + 255) / 256, 256>>>(out, size, INFINITY);
		filter<<<all, 256>>>(in, n, level, out, gcount);
		for (int group = 2; group <= size; group *= 2)
			for (int distance = group / 2; distance > 0; distance /= 2)
				sortPass<<<(size / 2 + 255) / 256, 256>>>(out, size, group, distance);
		CHECK(cudaMemcpy(&count, gcount, sizeof(int), cudaMemcpyDeviceToHost));

		uchar4 *picture = window.begin();
		colors<<<all, 256>>>(out, picture, n, count);
		CHECK(cudaGetLastError());
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	CHECK(cudaFree(in));
	CHECK(cudaFree(out));
	CHECK(cudaFree(gcount));
	return 0;
}
