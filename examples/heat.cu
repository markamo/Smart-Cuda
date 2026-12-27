// Heat spreading through a metal plate, live. Hold the left mouse button to heat it yourself.
//
//     heatExample                      opens the window. Escape closes it
//     heatExample 300 picture.ppm      runs 300 frames without a window and saves the last one
#include "smartCuda_lib/smartCuda_window.h"

// each cell moves towards the average of its neighbours. the edges stay cold
__global__ void spread(smartView<const float> now, smartView<float> next)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x, j = threadIdx.y + blockIdx.y * blockDim.y;
	if (i < 1 || j < 1 || i >= now.sizeX() - 1 || j >= now.sizeY() - 1) return;
	float neighbours = now(i - 1, j) + now(i + 1, j) + now(i, j - 1) + now(i, j + 1);
	next(i, j) = (now(i, j) + 0.24f * (neighbours - 4 * now(i, j))) * 0.9999f;
}

// a round flame
__global__ void heat(smartView<float> plate, float x, float y, float radius)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x, j = threadIdx.y + blockIdx.y * blockDim.y;
	if (i < 1 || j < 1 || i >= plate.sizeX() - 1 || j >= plate.sizeY() - 1) return;
	if ((i - x) * (i - x) + (j - y) * (j - y) < radius * radius) plate(i, j) = 1;
}

int main(int argc, char **argv)
try
{
	const int n = 512;
	const int frames = argc > 1 ? atoi(argv[1]) : 0; // 0: until the window is closed
	const dim3 blocks(n / 16, n / 16), threads(16, 16);

	smartWindow window(800, 800, "Smart CUDA heat", frames == 0);
	auto now = smartOwn<float>(n, n);
	auto next = smartOwn<float>(n, n);

	for (int frame = 0; window.isOpen() && (frames == 0 || frame < frames); frame++)
	{
		float angle = frame * 0.02f; // two flames, circling
		heat<<<blocks, threads>>>(now, n / 2 + 150 * cosf(angle), n / 2 + 150 * sinf(angle), 12);
		heat<<<blocks, threads>>>(now, n / 2 - 80 * cosf(angle * 1.7f), n / 2 + 80 * sinf(angle * 1.7f), 8);

		smartSize i, j;
		if (window.mouse(i, j)) heat<<<blocks, threads>>>(now, (float)i, (float)j, 15);

		for (int step = 0; step < 20; step++)
		{
			spread<<<blocks, threads>>>(now, next);
			swap(now, next);
		}
		window.show(now, 0, 1);
	}
	smartWait();
	if (argc > 2) window.save(argv[2]);
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
