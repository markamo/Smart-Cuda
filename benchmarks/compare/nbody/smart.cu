#include "smartCuda_lib/smartCuda_030.h"

std::vector<float4> run(const std::vector<float4> &bodies)
{
	const int n = (int)bodies.size();
	std::vector<float4> pulls(n);
	smartFor(i, n, bodies, pulls)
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
		pulls[i] = make_float4(ax, ay, az, 0);
	};
	return pulls;
}
