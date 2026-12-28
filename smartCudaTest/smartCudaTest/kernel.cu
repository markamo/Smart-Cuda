// Smart CUDA demo: adds two arrays on the GPU.
#include "smartCuda_lib/smartCuda.h"

__global__ void addKernel(int *c, const int *a, const int *b, int size)
{
	for (int i = __global_index(); i < size; i += __stride())
	{
		c[i] = a[i] + b[i];
	}
}

int main()
{
	const int arraySize = 100;
	cudaError_t cudaStatus = cudaSuccess;

	////allocate arrays and wrap them. scopeLocal frees them at the end of the scope
	smartArrayWrapper<int,smartHost> wHa(smartArray<int,smartHost>(arraySize), arraySize, scopeLocal);
	smartArrayWrapper<int,smartHost> wHb(smartArray<int,smartHost>(arraySize), arraySize, scopeLocal);
	smartArrayWrapper<int,smartHost> wHc(smartArray<int,smartHost>(arraySize), arraySize, scopeLocal);

	smartArrayWrapper<int,smartDevice> wDa(smartArray<int,smartDevice>(arraySize), arraySize, scopeLocal);
	smartArrayWrapper<int,smartDevice> wDb(smartArray<int,smartDevice>(arraySize), arraySize, scopeLocal);
	smartArrayWrapper<int,smartDevice> wDc(smartArray<int,smartDevice>(arraySize), arraySize, scopeLocal);

	smartSequence(wHa.inner_ptr(), arraySize, 0); ////0, 1, 2, ...
	smartFill(wHb.inner_ptr(), arraySize, 10);

	////copy to the device, add, copy back
	wDa = wHa;
	wDb = wHb;
	addKernel<<<2, 64>>>(wDc.inner_ptr(), wDa.inner_ptr(), wDb.inner_ptr(), arraySize);
	cudaStatus = wHc = wDc;
	if (cudaStatus != cudaSuccess)
	{
		fprintf(stderr, "Demo failed: %s\n", cudaGetErrorString(cudaStatus));
		return 1;
	}

	for (int i = 0; i < arraySize; i += 10)
	{
		printf("index %d: %d + %d = %d\n", i, wHa[i], wHb[i], wHc[i]);
	}
	return 0;
}
