// Random values above a level that goes up and down, sorted from dark to bright. In Thrust
// With a file name, such as a.ppm, it saves picture 100 instead of opening a window
#include "../picture_window.h"
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/tabulate.h>
#include <thrust/fill.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <cmath>

// a random number from 0 to 1, from its position
__device__ float randomAt(unsigned int i)
{
	unsigned int v = i * 374761393u + 1;
	v = (v ^ (v >> 15)) * 2246822519u;
	v = (v ^ (v >> 13)) * 3266489917u;
	return ((v ^ (v >> 16)) >> 8) / 16777216.0f;
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	thrust::device_vector<float> in(n), out(n);
	thrust::tabulate(in.begin(), in.end(), [=] __device__ (int k) { return randomAt(k); });
	PictureWindow window(w, h, "sort", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;
		const float level = 0.5f - 0.4f * cosf(time);
		auto end = thrust::copy_if(in.begin(), in.end(), out.begin(), [=] __device__ (float v) { return v > level; });
		thrust::sort(out.begin(), end);
		thrust::fill(end, out.end(), 0.0f); // the places behind the last value stay dark

		uchar4 *picture = window.begin();
		thrust::transform(thrust::device, out.begin(), out.end(), picture, [=] __device__ (float v) { return heatColor(v, 0, 1); });
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	return 0;
}
