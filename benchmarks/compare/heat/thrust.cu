#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <vector>

struct Spread
{
	const float *now;
	float *next;
	int w, h;
	__device__ void operator()(int k) const
	{
		int i = k % w, j = k / w;
		if (i < 1 || j < 1 || i >= w - 1 || j >= h - 1) return;
		next[k] = 0.25f * (now[k - 1] + now[k + 1] + now[k - w] + now[k + w]);
	}
};

std::vector<float> run(std::vector<float> plate, int w, int h, int steps)
{
	thrust::device_vector<float> now(plate.begin(), plate.end()), next = now; // next: the edge
	for (int s = 0; s < steps; s++)
	{
		thrust::for_each_n(thrust::device, thrust::counting_iterator<int>(0), w * h, Spread{now.data().get(), next.data().get(), w, h});
		now.swap(next);
	}
	thrust::copy(now.begin(), now.end(), plate.begin());
	return plate;
}
