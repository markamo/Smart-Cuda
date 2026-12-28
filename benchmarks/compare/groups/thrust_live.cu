// A mosaic. Every tile gets the mean of its pixels. In Thrust
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/tabulate.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <cmath>

// a wave that spreads from the point (x, y)
__device__ float ring(float i, float j, float x, float y, float time)
{
	return cosf(0.2f * sqrtf((i - x) * (i - x) + (j - y) * (j - y)) - 5 * time);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	const int tiles = (w / 16) * (h / 16);
	thrust::device_vector<int> tile(n), sorted(n);
	thrust::device_vector<float> value(n), sum(tiles), count(tiles);
	thrust::tabulate(tile.begin(), tile.end(), [=] __device__ (int k) { return k % w / 16 + w / 16 * (k / w / 16); });
	PictureWindow window(w, h, "groups", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;

		thrust::tabulate(value.begin(), value.end(), [=] __device__ (int k) { return ring(k % w, k / w, 320, 240, time); });
		sorted = tile;
		thrust::sort_by_key(sorted.begin(), sorted.end(), value.begin());
		thrust::reduce_by_key(sorted.begin(), sorted.end(), value.begin(), thrust::make_discard_iterator(), sum.begin());
		thrust::reduce_by_key(sorted.begin(), sorted.end(), thrust::constant_iterator<float>(1), thrust::make_discard_iterator(), count.begin());

		uchar4 *picture = window.begin();
		const float *s = sum.data().get(), *c = count.data().get();
		thrust::transform(thrust::device, tile.begin(), tile.end(), picture, [=] __device__ (int t) { return heatColor(s[t] / c[t], -1, 1); });
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	return 0;
}
