#include <thrust/device_vector.h>
#include <thrust/inner_product.h>
#include <vector>

double run(const std::vector<float> &x, const std::vector<float> &y)
{
	thrust::device_vector<float> gx(x.begin(), x.end()), gy(y.begin(), y.end());
	return thrust::inner_product(gx.begin(), gx.end(), gy.begin(), 0.0);
}
