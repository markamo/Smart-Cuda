#include <thrust/device_vector.h>
#include <thrust/transform.h>
#include <vector>

struct Add
{
	float a;
	__host__ __device__ float operator()(float x, float y) const { return a * x + y; }
};

std::vector<float> run(float a, const std::vector<float> &x, std::vector<float> y)
{
	thrust::device_vector<float> gx(x.begin(), x.end()), gy(y.begin(), y.end());
	thrust::transform(gx.begin(), gx.end(), gy.begin(), gy.begin(), Add{a});
	thrust::copy(gy.begin(), gy.end(), y.begin());
	return y;
}
