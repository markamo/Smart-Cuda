// Two waves on water. y += a * x adds them. In Thrust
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

// a wave that spreads from the point (x, y)
__device__ float ring(float i, float j, float x, float y, float time)
{
	return cosf(0.2f * sqrtf((i - x) * (i - x) + (j - y) * (j - y)) - 5 * time);
}

int main(int argc, char **argv)
{
	const int w = 640, h = 480, n = w * h;
	thrust::device_vector<float> x(n), y(n);
	PictureWindow window(w, h, "add", argc < 2);

	for (int frame = 0; window.isOpen() && (argc < 2 || frame < 100); frame++)
	{
		const float time = frame * 0.02f;

		thrust::tabulate(x.begin(), x.end(), [=] __device__ (int k) { return ring(k % w, k / w, 200, 240, time); });
		thrust::tabulate(y.begin(), y.end(), [=] __device__ (int k) { return ring(k % w, k / w, 440, 240, time); });
		const float a = 1;
		thrust::transform(x.begin(), x.end(), y.begin(), y.begin(), [=] __device__ (float x, float y) { return a * x + y; });

		uchar4 *picture = window.begin();
		thrust::transform(thrust::device, y.begin(), y.end(), picture, [=] __device__ (float v) { return heatColor(v, -2, 2); });
		window.show();
	}
	if (argc > 1) window.save(argv[1]);
	return 0;
}
