// A flame moves over a metal plate, and the heat spreads. In Thrust
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/tabulate.h>
#include <thrust/transform.h>
#include <cmath>

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	thrust::device_vector<float> now(n), next(n);
	thrust::counting_iterator<int> first(0);
	PictureWindow window(w, h, "heat", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;
		const float x = 320 + 200 * cosf(time), y = 240 + 150 * sinf(time);
		float *plate = now.data().get();
		thrust::for_each_n(thrust::device, first, n, [=] __device__ (int k)
		{
			const int i = k % w, j = k / w;
			if ((i - x) * (i - x) + (j - y) * (j - y) < 100) plate[k] = 1;
		});
		for (int step = 0; step < 20; step++)
		{
			const float *a = now.data().get(); // the pointers change with every swap
			float *b = next.data().get();
			thrust::for_each_n(thrust::device, first, n, [=] __device__ (int k)
			{
				const int i = k % w, j = k / w;
				if (i < 1 || j < 1 || i >= w - 1 || j >= h - 1) return;
				b[k] = 0.25f * (a[k - 1] + a[k + 1] + a[k - w] + a[k + w]);
			});
			now.swap(next);
		}

		uchar4 *picture = window.begin();
		thrust::transform(thrust::device, now.begin(), now.end(), picture, [=] __device__ (float v) { return heatColor(v, 0, 1); });
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	return 0;
}
