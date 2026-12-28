#include "smartCuda_lib/smartCuda.h"

int sumFromSecondFile(int* d, int n)
{
	int* r = smartArray<int,smartDevice>(1);
	int out = -1;
	smartBlockReduceSUM(d, r, n);
	smartCopyDevice2Host(&out, r, 1);
	smartFree(r, smartDevice);
	return out;
}

// uses the random states created by the other file, without initializing anything
cudaError_t randomFromSecondFile(float* d, int n) { return smartRandu(d, n); }

__global__ static void secondFileKernel(float* out) { *out = unif_grand<float>(defaultStates, 0); }

// a repeated init must keep the states, and link this file's kernels to them
float initAgainInSecondFile(curandState** states)
{
	float* d = smartArray<float,smartDevice>(1);
	float out = -1;
	if (initDefaultRand(8192, 999) == cudaSuccess) secondFileKernel<<<1, 1>>>(d);
	smartCopyDevice2Host(&out, d, 1);
	smartFree(d, smartDevice);
	*states = defaultStates;
	return out;
}
