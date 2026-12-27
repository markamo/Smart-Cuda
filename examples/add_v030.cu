// Adds two arrays on the GPU
#include "smartCuda_lib/smartCuda_030.h"

__global__ void add(smartView<const float> a, smartView<const float> b, smartView<float> c)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < c.size()) c[i] = a[i] + b[i];
}

int main()
{
	std::vector<float> x(1000, 1.5f), y(1000, 2.0f);

	auto a = smartOwn<float>(1000); // GPU memory, freed automatically
	auto b = smartOwn<float>(1000);
	auto c = smartOwn<float>(1000);

	a = x; // to the GPU
	b = y;
	add<<<4, 256>>>(a, b, c);
	smartBorrow(x) = c; // and back, into the vector

	printf("1.5 + 2.0 = %.1f\n", x[999]);
}
