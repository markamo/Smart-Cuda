#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>
#include <vector>

struct Pull
{
	const float4 *bodies;
	int n;
	__device__ float4 operator()(int i) const
	{
		const float4 me = bodies[i];
		float ax = 0, ay = 0, az = 0;
		for (int j = 0; j < n; j++)
		{
			const float4 other = bodies[j];
			float dx = other.x - me.x, dy = other.y - me.y, dz = other.z - me.z;
			float near = 1 / sqrtf(dx * dx + dy * dy + dz * dz + 0.001f);
			float strength = other.w * near * near * near;
			ax += dx * strength; ay += dy * strength; az += dz * strength;
		}
		return make_float4(ax, ay, az, 0);
	}
};

std::vector<float4> run(const std::vector<float4> &bodies)
{
	const int n = (int)bodies.size();
	thrust::device_vector<float4> gbodies(bodies.begin(), bodies.end()), gpulls(n);
	thrust::counting_iterator<int> first(0);
	thrust::transform(thrust::device, first, first + n, gpulls.begin(), Pull{gbodies.data().get(), n});
	std::vector<float4> pulls(n);
	thrust::copy(gpulls.begin(), gpulls.end(), pulls.begin());
	return pulls;
}
