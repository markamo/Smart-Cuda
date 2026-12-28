#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <vector>

struct Above
{
	float level;
	__host__ __device__ bool operator()(float v) const { return v > level; }
};

std::vector<float> run(const std::vector<float> &values, float level)
{
	thrust::device_vector<float> in(values.begin(), values.end()), out(values.size());
	out.erase(thrust::copy_if(in.begin(), in.end(), out.begin(), Above{level}), out.end());
	thrust::sort(out.begin(), out.end());
	std::vector<float> result(out.size());
	thrust::copy(out.begin(), out.end(), result.begin());
	return result;
}
