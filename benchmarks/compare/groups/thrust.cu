#include <thrust/device_vector.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <vector>

// every group needs at least one value, or the groups after it move up
std::vector<float> run(const std::vector<int> &group, const std::vector<float> &value, int groups)
{
	thrust::device_vector<int> ggroup(group.begin(), group.end());
	thrust::device_vector<float> gvalue(value.begin(), value.end()), sum(groups), count(groups);
	thrust::sort_by_key(ggroup.begin(), ggroup.end(), gvalue.begin());
	thrust::reduce_by_key(ggroup.begin(), ggroup.end(), gvalue.begin(), thrust::make_discard_iterator(), sum.begin());
	thrust::reduce_by_key(ggroup.begin(), ggroup.end(), thrust::constant_iterator<float>(1), thrust::make_discard_iterator(), count.begin());
	thrust::transform(sum.begin(), sum.end(), count.begin(), sum.begin(), thrust::divides<float>());
	std::vector<float> mean(groups);
	thrust::copy(sum.begin(), sum.end(), mean.begin());
	return mean;
}
