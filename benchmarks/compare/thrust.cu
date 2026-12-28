#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <cstdio>
#include <vector>

struct Blur
{
	const float *in;
	float *out;
	int w, h;
	__device__ void operator()(int k) const
	{
		int i = k % w, j = k / w;
		if (i < 1 || j < 1 || i >= w - 1 || j >= h - 1) return;
		out[k] = (in[k - 1] + in[k + 1] + in[k - w] + in[k + w]) / 4;
	}
};

int main()
{
	const int w = 640, h = 480;
	std::vector<float> image(w * h, 1.0f);
	thrust::device_vector<float> in(image.begin(), image.end()), out(w * h);
	thrust::for_each_n(thrust::device, thrust::counting_iterator<int>(0), w * h, Blur{in.data().get(), out.data().get(), w, h});
	thrust::copy(out.begin(), out.end(), image.begin());
	printf("%g %g\n", image[0], image[1 + w]);
}
