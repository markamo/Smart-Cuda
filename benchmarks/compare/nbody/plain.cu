#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s\n", cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void findPulls(const float4 *bodies, float4 *pulls, int n)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i >= n) return;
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
}

std::vector<float4> run(const std::vector<float4> &bodies)
{
	const int n = (int)bodies.size();
	const size_t bytes = n * sizeof(float4);
	float4 *gbodies, *gpulls;
	CHECK(cudaMalloc(&gbodies, bytes));
	CHECK(cudaMalloc(&gpulls, bytes));
	CHECK(cudaMemcpy(gbodies, bodies.data(), bytes, cudaMemcpyHostToDevice));
	findPulls<<<(n + 255) / 256, 256>>>(gbodies, gpulls, n);
	CHECK(cudaGetLastError());
	std::vector<float4> pulls(n);
	CHECK(cudaMemcpy(pulls.data(), gpulls, bytes, cudaMemcpyDeviceToHost));
	CHECK(cudaFree(gbodies));
	CHECK(cudaFree(gpulls));
	return pulls;
}
