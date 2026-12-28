/*
 *  SMART CUDA 0.2.1 (27th Dec, 2026)
 *
 *
 *  Copyright 2013 by Mark Amo-Boateng (smartcuda@outlook.com)
 *
 *  For tutorials and more information, go to:
 *  http://markamo.github.io/Smart-Cuda/
 *
 *
 */

#pragma once

#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "cuda_occupancy.h" 
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
//#include <stdarg.h>

//#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 200)
//    #define printf(f, ...) ((void)(f, __VA_ARGS__),0)
//#endif

#define CUDA_CALL(x) do { if((x) != cudaSuccess) { \
printf("Error at %s:%d\n",__FILE__,__LINE__); \
return EXIT_FAILURE;}} while(0)

////memory allocations
#define smartHost 0
#define smartDevice 1
#define smartPinnedHost 2
#define smartInlineArray 11 //// or smartInlineArray
#define smartFunction 11 ///// for future purposes


////memory lifespan
////scopeLocal: the wrapper frees the memory when it goes out of scope
////scopeGlobal: the memory is kept, unless __clean_globals is ON or destroy()/smartFree is called
////scopeBorrowed: the memory belongs to someone else, and the wrapper never frees it
#define scopeLocal false
#define scopeGlobal true
enum smartBorrowedScope { scopeBorrowed = 2 };

////deallocating global wrapper memories////
#define ON true
#define OFF false

////memory initialization /////
#define _MEMSET_INIT_VAL_ 0
#define _OUT_OF_BOUNDS_VAL_ -99999

static bool __clean_globals = false;
//bool smartGlobalFree = false;

static int __device_id = 0;

#define CUDA_ERR(x) do { if((x) != cudaSuccess) { \
printf("Error at %s:%d\n",__FILE__,__LINE__); \
return EXIT_FAILURE;}} while(0)
 
#define smartKernel(name)              __global__ void name ## _kernel
#define smartKernelName(name)          name ## _kernel

#define launch_smartKernel(name, gridDim, blockDim, sharedBytes, streamId, ...) \
    name ## _kernel<<< (gridDim) , (blockDim), (sharedBytes), (streamId) >>>(__VA_ARGS__)


//#define parfor(int e_idx = start_idx; e_idx < end_index; e_idx++ ) \

////sizes, lengths and positions. 64-bit, so arrays can have more than 2^31 elements.
////signed, because navigation uses negative steps.
typedef long long smartSize;

////used to tell a size from a bool flag: f(ptr, 100, 10) is 2D, f(ptr, 100, false) is 1D with a flag
template <typename B> struct smartOnlyBool {};
template <> struct smartOnlyBool<bool> { typedef int type; };
template <typename N> struct smartNotBool { typedef int type; };
template <> struct smartNotBool<bool> {};
template <> struct smartNotBool<smartBorrowedScope> {};
////the scope argument of a wrapper: scopeLocal, scopeGlobal or scopeBorrowed
template <typename B> struct smartOnlyScope {};
template <> struct smartOnlyScope<bool> { typedef int type; };
template <> struct smartOnlyScope<smartBorrowedScope> { typedef int type; };

 struct launchConfig
 {
	 int blocks;
	 int threads;

 };

 
inline launchConfig getLaunchConfig (smartSize datasize, int num_shared = 1, int deviceID = __device_id)
 {
	 int temp_blocks = 65536, temp_threads = 1024;
	 int t_idx = 0; int b_idx = 0;

	 for(t_idx = 0; t_idx < 10; t_idx++)
	 {
		 if((1 << t_idx) >= num_shared)
		 {
			 temp_threads = (1 << t_idx);
			 break;
		 }
	 }

	 for (b_idx = 0; b_idx <= 16; b_idx++)
	 {
		 if ((1 << b_idx) * temp_threads >= datasize)
		 {
			 temp_blocks = (1 << b_idx);
			 break;
		 }
	 }

	 ////another check to make sure all data points are computed
	 ////increase the size of threads in the block
	 if (temp_blocks * temp_threads < datasize)
	 {
		for(t_idx = t_idx; t_idx < 10; t_idx++)	
		{
			if((1 << t_idx) * temp_blocks >= datasize)
			{
				temp_threads = (1 << t_idx);
				break;
			}
		}
	 }
	
	 ////final check on sufficient threads
	 if (temp_blocks * temp_threads < datasize)
	 {

		 temp_threads = (1 << t_idx);
		 printf("\nInsufficient threads to compute given data! Please revise kernel algorithm!! Launching with maximum thread configuration\n");
		 printf("\nRequired Threads \t= \t%lld \nTotal threads Launched \t= \t%d  \nBlocks per grid\t=\t%d \nThreads per block\t=\t%d\n",datasize,temp_threads * temp_blocks,temp_blocks,temp_threads);
	 }

	 launchConfig lc;
	 lc.blocks = temp_blocks;
	 lc.threads = temp_threads;

	 return lc;
 }

template <typename T> 
__host__ __device__ void smartFill(T *dev_Array, const smartSize size, const T init)
{
    smartSize i = 0;
	for (i = 0; i < size; i++)
	{
		dev_Array[i] = init;
		//i += 1;
	}    
	
}

template <typename T> 
__host__ __device__ void smartSequence(T *dev_Array, const smartSize size, const T init, T step = 1)
{
    smartSize i = 0;
	for (i = 0; i < size; i++)
	{
		dev_Array[i] = init + i * step;
		//i += 1;
	}    	
}

template <typename T> 
__global__ void smartFillAsync_core(T *dev_Array, const smartSize size, const T init)
{
    smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		dev_Array[i] = init;
		i += blockDim.x * gridDim.x;
	}  
	
}

template <typename T> 
__global__ void smartSequenceAsync_core(T *dev_Array, const smartSize size, const T init, T step = 1)
{
    smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		dev_Array[i] = init + i * step;
		i += blockDim.x * gridDim.x;
	}    	
}


template <typename T> 
__host__ __device__ cudaError_t smartFillAsync35(T *dev_Array, const smartSize size, const T init)
{
	cudaError_t cudaStatus = cudaSuccess;
    smartFillAsync_core<<<128, 128>>>(dev_Array, size, init);
	////check for launch errors
	cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
		//////goto Error;
	}
	return cudaStatus;
}

template <typename T> 
__host__ __device__ cudaError_t smartSequenceAsync35(T *dev_Array, const smartSize size, const T init, T step = 1)
{
	cudaError_t cudaStatus = cudaSuccess;
    smartSequenceAsync_core<<<128, 128>>>(dev_Array, size, init,step);
	////check for launch errors
	cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
		//////goto Error;
	}
	return cudaStatus;
}

template <typename T> 
__host__ cudaError_t smartFillAsync(T *dev_Array, const smartSize size, const T init)
{
	cudaError_t cudaStatus = cudaSuccess;
    smartFillAsync_core<<<128, 128>>>(dev_Array, size, init);
	////check for launch errors
	cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
		//////goto Error;
	}
	return cudaStatus;
}

template <typename T> 
__host__ cudaError_t smartSequenceAsync(T *dev_Array, const smartSize size, const T init, T step = 1)
{
	cudaError_t cudaStatus = cudaSuccess;
    smartSequenceAsync_core<<<128, 128>>>(dev_Array, size, init,step);
	////check for launch errors
	cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
		//////goto Error;
	}
	return cudaStatus;
}

template <typename T> 
	inline T* seq_allocSmartDeviceArrayAsync( int size, T init = 0, bool setINI = false, T step=1) ////, cudaError_t cudaStatus = cudaSuccess)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	 cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("CUDA Memory Allocation(1D) failed!\n");
        //////goto Error;
    }

	/*if (setINI)
	{
		smartFillAsync_core<<<128, 128>>>(dev_Array, size, init);
		cudaDeviceSynchronize();
	}*/

	if (setINI)
	{
		smartSequenceAsync_core<<<128, 128>>>(dev_Array, size, init,step);
		////check for launch errors
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
			//////goto Error;
		}

		cudaDeviceSynchronize();
		////check for sync errors
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			printf("cudaDeviceSynchronize returned error code %d after launching Memory Initialization!\n", cudaStatus);
			////goto Error;
		}
	}
	
////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}

template <typename T> 
	inline T* allocSmartDeviceArrayAsync( int size, T init = 0, bool setINI = false)////, cudaError_t cudaStatus = cudaSuccess)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	 cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("CUDA Memory Allocation(1D) failed\n!");
        //////goto Error;
    }

	/*if (setINI)
	{
		smartFillAsync_core<<<128, 128>>>(dev_Array, size, init);
		cudaDeviceSynchronize();
	}*/

	if (setINI)
	{
		smartFillAsync_core<<<128, 128>>>(dev_Array, size, init);
		////check for launch errors
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
			//////goto Error;
		}

		cudaDeviceSynchronize();
		////check for sync errors
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			printf("cudaDeviceSynchronize returned error code %d after launching Memory Initialization!\n", cudaStatus);
			////goto Error;
		}
	}
	
////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}

template <typename T> 
	inline T* seq_allocSmartDeviceArray( int size, T init = 0, bool setINI = false, T step=1) ////, cudaError_t cudaStatus = cudaSuccess)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	 cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("CUDA Memory Allocation(1D) failed!\n");
        //////goto Error;
    }

	if (setINI)
	{
		smartSequenceAsync(dev_Array, size, init, step);
		cudaDeviceSynchronize();
	}
	
//////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}

template <typename T> 
	inline T* allocSmartDeviceArray( int size, T init = 0, bool setINI = false) ////, cudaError_t cudaStatus = cudaSuccess)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	 cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("CUDA Memory Allocation(1D) failed\n!");
        //////goto Error;
    }

	if (setINI)
	{
		smartFillAsync(dev_Array, size, init);
		cudaDeviceSynchronize();
	}
	
//////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}
	
template <typename T> 
	inline T* allocSmartDeviceArrayAsync( int sizeX, int sizeY, T init = 0, bool setINI = false) ////, cudaError_t cudaStatus = cudaSuccess)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY;
	 cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("CUDA Memory Allocation(2D) failed!\n");
        //////goto Error;
    }

	/*if (setINI)
	{
		smartFillAsync_core<<<128, 128>>>(dev_Array, size, init);
		cudaDeviceSynchronize();
	}*/

	if (setINI)
	{
		smartFillAsync_core<<<128, 128>>>(dev_Array, size, init);
		////check for launch errors
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
			//////goto Error;
		}

		cudaDeviceSynchronize();
		////check for sync errors
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			printf("cudaDeviceSynchronize returned error code %d after launching Memory Initialization!\n", cudaStatus);
			////goto Error;
		}
	}
	
////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}

template <typename T> 
	inline T* seq_allocSmartDeviceArrayAsync( int sizeX, int sizeY, T init = 0, bool setINI = false, T step = 1) ////, cudaError_t cudaStatus = cudaSuccess)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY;
	 cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("CUDA Memory Allocation(2D) failed!\n");
        //////goto Error;
    }

	/*if (setINI)
	{
		smartFillAsync_core<<<128, 128>>>(dev_Array, size, init);
		cudaDeviceSynchronize();
	}*/

	if (setINI)
	{
		smartSequenceAsync_core<<<128, 128>>>(dev_Array, size, init, step);
		////check for launch errors
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
			//////goto Error;
		}

		cudaDeviceSynchronize();
		////check for sync errors
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			printf("cudaDeviceSynchronize returned error code %d after launching Memory Initialization!\n", cudaStatus);
			////goto Error;
		}
	}
	
////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}
	
template <typename T> 
	inline T* allocSmartDeviceArray( int sizeX, int sizeY, T init = 0, bool setINI = false) ////, cudaError_t cudaStatus = cudaSuccess)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY;
	 cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("CUDA Memory Allocation(2D) failed!\n");
        //////goto Error;
    }

	if (setINI)
	{
		smartFillAsync(dev_Array, size, init);
		cudaDeviceSynchronize();
	}
	
//////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}

template <typename T> 
	inline T* seq_allocSmartDeviceArray( int sizeX, int sizeY, T init = 0, bool setINI = false, T step =1) ////, cudaError_t cudaStatus = cudaSuccess)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY;
	 cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("CUDA Memory Allocation(2D) failed!\n");
        //////goto Error;
    }

	if (setINI)
	{
		smartSequenceAsync(dev_Array, size, init, step);
		cudaDeviceSynchronize();
	}
	
//////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}
	
template <typename T> 
	inline T* allocSmartDeviceArrayAsync( int sizeX, int sizeY, int sizeZ, T init = 0, bool setINI = false) ////, cudaError_t cudaStatus = cudaSuccess)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY * sizeZ;
	 cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("CUDA Memory Allocation(3D) failed!\n");
        //////goto Error;
    }

	/*if (setINI)
	{
		smartFillAsync_core<<<128, 128>>>(dev_Array, size, init);
		cudaDeviceSynchronize();
	}*/

	if (setINI)
	{
		smartFillAsync_core<<<128, 128>>>(dev_Array, size, init);
		////check for launch errors
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
			//////goto Error;
		}

		cudaDeviceSynchronize();
		////check for sync errors
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			printf("cudaDeviceSynchronize returned error code %d after launching Memory Initialization!\n", cudaStatus);
			////goto Error;
		}
	}
	
////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}

	template <typename T> 
	inline T* seq_allocSmartDeviceArrayAsync( int sizeX, int sizeY, int sizeZ, T init = 0, bool setINI = false, T step =1) ////, cudaError_t cudaStatus = cudaSuccess)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY * sizeZ;
	 cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("CUDA Memory Allocation(3D) failed!\n");
        //////goto Error;
    }

	/*if (setINI)
	{
		smartFillAsync_core<<<128, 128>>>(dev_Array, size, init);
		cudaDeviceSynchronize();
	}*/

	if (setINI)
	{
		smartSequenceAsync_core<<<128, 128>>>(dev_Array, size, init, step);
		////check for launch errors
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
			//////goto Error;
		}

		cudaDeviceSynchronize();
		////check for sync errors
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			printf("cudaDeviceSynchronize returned error code %d after launching Memory Initialization!\n", cudaStatus);
			////goto Error;
		}
	}
	
////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}

template <typename T> 
	inline T* allocSmartDeviceArray( int sizeX, int sizeY, int sizeZ, T init = 0, bool setINI = false) ////, cudaError_t cudaStatus = cudaSuccess)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY * sizeZ;
	 cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("CUDA Memory Allocation(3D) failed!\n");
        //////goto Error;
    }

	if (setINI)
	{
		smartFillAsync(dev_Array, size, init);
		cudaDeviceSynchronize();
	}
	
//////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}

template <typename T> 
	inline T* seq_allocSmartDeviceArray( int sizeX, int sizeY, int sizeZ,T init = 0, bool setINI = false, T step =1) ////, cudaError_t cudaStatus = cudaSuccess)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY * sizeZ;
	 cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("CUDA Memory Allocation(3D) failed!\n");
        //////goto Error;
    }

	if (setINI)
	{
		smartSequenceAsync(dev_Array, size, init, step);
		cudaDeviceSynchronize();
	}
	
////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}
	
template <typename T> 
	inline T* allocSmartDeviceArrayAsync( int sizeX, int sizeY, int sizeZ, int sizeW, T init = 0, bool setINI = false) ////, cudaError_t cudaStatus = cudaSuccess)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY * sizeZ * sizeW;
	 cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("CUDA Memory Allocation(4D) failed!\n");
        //////goto Error;
    }

	/*if (setINI)
	{
		smartFillAsync_core<<<128, 128>>>(dev_Array, size, init);
		cudaDeviceSynchronize();
	}*/

	if (setINI)
	{
		smartFillAsync_core<<<128, 128>>>(dev_Array, size, init);
		////check for launch errors
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
			//////goto Error;
		}

		cudaDeviceSynchronize();
		////check for sync errors
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			printf("cudaDeviceSynchronize returned error code %d after launching Memory Initialization!\n", cudaStatus);
			////goto Error;
		}
	}
	
////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}

template <typename T> 
	inline T* seq_allocSmartDeviceArrayAsync( int sizeX, int sizeY, int sizeZ, int sizeW, T init = 0, T step=1, bool setINI = false) ////, cudaError_t cudaStatus = cudaSuccess)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY * sizeZ * sizeW;
	 cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("CUDA Memory Allocation(4D) failed!\n");
        //////goto Error;
    }

	/*if (setINI)
	{
		smartFillAsync_core<<<128, 128>>>(dev_Array, size, init);
		cudaDeviceSynchronize();
	}*/

	if (setINI)
	{
		smartSequenceAsync_core<<<128, 128>>>(dev_Array, size, init, step);
		////check for launch errors
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
			//////goto Error;
		}

		cudaDeviceSynchronize();
		////check for sync errors
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			printf("cudaDeviceSynchronize returned error code %d after launching Memory Initialization!\n", cudaStatus);
			////goto Error;
		}
	}
	
////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}

template <typename T> 
	inline T* allocSmartDeviceArray( int sizeX, int sizeY, int sizeZ, int sizeW, T init = 0, bool setINI = false) ////, cudaError_t cudaStatus = cudaSuccess)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY * sizeZ * sizeW;
	 cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("CUDA Memory Allocation(4D) failed!\n");
        //////goto Error;
    }

	if (setINI)
	{
		smartFillAsync(dev_Array, size, init);
		cudaDeviceSynchronize();
	}
	
////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}

template <typename T> 
	inline T* seq_allocSmartDeviceArray( int sizeX, int sizeY, int sizeZ, int sizeW, T init = 0, T step=1, bool setINI = false) ////, cudaError_t cudaStatus = cudaSuccess)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY * sizeZ * sizeW;
	 cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("CUDA Memory Allocation(4D) failed!\n");
        //////goto Error;
    }

	if (setINI)
	{
		smartSequenceAsync(dev_Array, size, init, step);
		cudaDeviceSynchronize();
	}
	
	
////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}

template <typename T> 
	inline cudaError_t smartDeviceFree(T* dev_mem)
	{
		cudaError_t cudaStatus = cudaSuccess;
		cudaFree(dev_mem);
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Cuda Memory Release failed: %s\n", cudaGetErrorString(cudaStatus));
			//////goto Error;
		}
		return cudaStatus;
	}

template <typename T> 
	inline cudaError_t smartDeviceFree(T* dev_mem, cudaError_t &cudaStatus)
	{
		////cudaError_t cudaStatus;
		cudaFree(dev_mem);
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Cuda Memory Release failed: %s\n", cudaGetErrorString(cudaStatus));
			//////goto Error;
		}
		return cudaStatus;
	}

template <typename T> 
	inline cudaError_t smartHostFree(T* dev_mem)
	{
		cudaError_t cudaStatus = cudaSuccess;
		free(dev_mem);
		dev_mem = NULL;
			
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Cuda Memory Release failed: %s\n", cudaGetErrorString(cudaStatus));
			//////goto Error;
		}
		return cudaStatus;
	}

template <typename T> 
	inline cudaError_t smartHostFree(T* dev_mem, cudaError_t &cudaStatus)
	{
		////cudaError_t cudaStatus;
		free(dev_mem);
		dev_mem = NULL;
			
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Cuda Memory Release failed: %s\n", cudaGetErrorString(cudaStatus));
			//////goto Error;
		}
		return cudaStatus;
	}

template <typename T> 
	inline cudaError_t smartPinnedHostFree(T* dev_mem)
	{
		cudaError_t cudaStatus = cudaSuccess;
		cudaFreeHost(dev_mem);
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Cuda Memory Release failed: %s\n", cudaGetErrorString(cudaStatus));
			//////goto Error;
		}
		return cudaStatus;
	}

template <typename T> 
	inline cudaError_t smartPinnedHostFree(T* dev_mem, cudaError_t &cudaStatus)
	{
		////cudaError_t cudaStatus;
		cudaFreeHost(dev_mem);
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Cuda Memory Release failed: %s\n", cudaGetErrorString(cudaStatus));
			//////goto Error;
		}
		return cudaStatus;
	}


template <typename T> 
__host__ __device__
inline cudaError_t smartInlineArrayFree(T* dev_mem)
{
	cudaError_t cudaStatus = cudaSuccess;
	free(dev_mem);
	dev_mem = NULL;
	return cudaStatus;
}

template <typename T> 
__host__ __device__
inline cudaError_t smartInlineArrayFree(T* dev_mem, cudaError_t &cudaStatus)
{
	cudaStatus = cudaSuccess;
	////cudaError_t cudaStatus;
	free(dev_mem);
	dev_mem = NULL;

	return cudaStatus;
}

template <typename T> 
	inline cudaError_t freeSmartDeviceArray(T* dev_mem, int array_type)
	{
		cudaError_t cudaStatus = cudaSuccess;
		if (array_type == smartDevice)
		{
			cudaFree(dev_mem);
			cudaStatus = cudaGetLastError();
			if (cudaStatus != cudaSuccess) {
				printf("Cuda Device Memory Release failed: %s\n", cudaGetErrorString(cudaStatus));
				//////goto Error;
			}
			return cudaStatus;
		}
		else if (array_type == smartInlineArray)
		{
			cudaStatus = cudaSuccess;
			free(dev_mem);
			dev_mem = NULL;
			return cudaStatus;
		}
		else
		{
			cudaStatus = cudaErrorMemoryAllocation;
			printf("Cuda Device Memory Release failed: Unknown Device memory\n");
			return cudaStatus;
		}
		//return cudaStatus;
	}

template <typename T> 
	inline cudaError_t freeSmartDeviceArray(T* dev_mem, int array_type, cudaError_t &cudaStatus)
	{
		////cudaError_t cudaStatus;
		if (array_type == smartDevice)
		{
			cudaFree(dev_mem);
			cudaStatus = cudaGetLastError();
			if (cudaStatus != cudaSuccess) {
				printf("Cuda Device Memory Release failed: %s\n", cudaGetErrorString(cudaStatus));
				//////goto Error;
			}
			return cudaStatus;
		}
		else if (array_type == smartInlineArray)
		{
			cudaStatus = cudaSuccess;
			free(dev_mem);
			dev_mem = NULL;
			return cudaStatus;
		}
		else
		{
			cudaStatus = cudaErrorMemoryAllocation;
			printf("Cuda Device Memory Release failed: Unknown Device memory\n");
			return cudaStatus;
		}
	}

	template <typename T>
cudaError_t smartCopyHost2Device(T* dev_mem, const T* host_mem, size_t size, cudaError_t cudaStatus = cudaSuccess)
{
	cudaStatus = cudaMemcpy(dev_mem, host_mem, size * sizeof(T), cudaMemcpyHostToDevice);
    if (cudaStatus != cudaSuccess) {
        printf("cudaMemcpy Host to Device failed!\n");
        //////goto Error;
    }
	return cudaStatus;
}

template <typename T>
cudaError_t smartCopyDevice2Host(T* host_mem, T* dev_mem, size_t size, cudaError_t cudaStatus = cudaSuccess)
{
	cudaStatus = cudaMemcpy(host_mem, dev_mem, size * sizeof(T), cudaMemcpyDeviceToHost);
    if (cudaStatus != cudaSuccess) {
        printf("cudaMemcpy Device to Host failed!\n");
        //////goto Error;
    }
	return cudaStatus;
}

template <typename T>
cudaError_t smartCopyDevice2DevicePeer(T* host_mem, int host_id, T* dev_mem, int src_id, size_t size, cudaError_t cudaStatus = cudaSuccess)
{
	cudaStatus = cudaMemcpyPeer(host_mem, host_id, dev_mem, src_id, size * sizeof(T));
    if (cudaStatus != cudaSuccess) {
        printf("cudaMemcpy Device to Device failed!\n");
        //////goto Error;
    }
	return cudaStatus;
}

template <typename T>
cudaError_t smartCopyDevice2Device(T* host_mem, T* dev_mem, size_t size, cudaError_t cudaStatus = cudaSuccess)
{
	cudaStatus = cudaMemcpy(host_mem, dev_mem, size * sizeof(T), cudaMemcpyDeviceToDevice);
    if (cudaStatus != cudaSuccess) {
        printf("cudaMemcpy Device to Device failed!\n");
        //////goto Error;
    }
	return cudaStatus;
}


template <typename T>
cudaError_t smartCopyHost2Host(T* host_mem, T* dev_mem, size_t size, cudaError_t cudaStatus = cudaSuccess)
{
	cudaStatus = cudaMemcpy(host_mem, dev_mem, size * sizeof(T), cudaMemcpyHostToHost);
    if (cudaStatus != cudaSuccess) {
        printf("cudaMemcpy Host to Host failed!\n");
        //////goto Error;
    }
	return cudaStatus;
}

/////BETA Code/////// 
//template<int X, int Y, int Z, int W>
class smartIndex
{
private: 
	smartSize dimX; smartSize dimY; smartSize dimZ; smartSize dimW;
public:
	__device__  __host__ smartIndex() 
	{
		
	}
	__device__  __host__  smartIndex(smartSize i,smartSize j=1, smartSize k=1, smartSize w=1) 
	{
		if((i < 0 || j < 0 || k < 0) || (w < 0)) 
		{
			// Take appropriate action here. This is just a placeholder response.
			printf("Array Dimensions [%lld][%lld][%lld][%lld] of smart Array is out of bounds\n",i,j,k,w);			
			//////exit(1);
		}
		dimX = i;dimY = j; dimZ = k; dimW = w;
	}
	
	__device__  __host__ smartSize operator()(smartSize i=1,smartSize j=1, smartSize k=1, smartSize w=1) 
	{
		if((i < 0 || j < 0 || k < 0) || (w < 0)) 
		{
			// Take appropriate action here. This is just a placeholder response.
			printf("Array Dimensions [%lld][%lld][%lld][%lld] of smart Array is out of bounds\n",i,j,k,w);			
			//////exit(1);
		}
		dimX = i;dimY = j; dimZ = k; dimW = w;
		return dimX * dimY * dimZ * dimW;
	}

	__device__  __host__
	smartSize getDimX() { return dimX; }
	__device__  __host__
	smartSize getDimY() { return dimY; }
	__device__  __host__
	smartSize getDimZ() { return dimZ; }
	__device__  __host__
	smartSize getDimW() { return dimW; }
};
/////End BETA Code/////// 

template <typename T, int mem_loc> 
	inline __host__ __device__ T* smartArray( smartSize sizeX) ////, cudaError_t &cudaStatus)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX;

	if (mem_loc == smartHost)
	{
		////allocate pageable host memory
		dev_Array = (T*)malloc(size * sizeof(T));
		if (NULL == dev_Array) {
			/* Handle error */
			printf("Dynamic Memory Allocation on Device failed!\n");
			cudaStatus = cudaErrorMemoryAllocation;
		}
		if (dev_Array != NULL) memset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));
	}
	else if (mem_loc == smartDevice)
	{
		cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
		if (cudaStatus != cudaSuccess) {
			printf("Dynamic Memory Allocation on Device failed!\n");
			//////goto Error;
		}
		if (dev_Array != NULL) cudaMemset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));
	}
	else if (mem_loc == smartPinnedHost) {		

		cudaStatus = cudaMallocHost((void**)&dev_Array, size * sizeof(T));
		if (cudaStatus != cudaSuccess) {
			printf("Dynamic Pinned Memory Allocation on Host failed!\n");
			//////goto Error;
		}
		if (dev_Array != NULL) memset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));
	}
	else if (mem_loc == smartInlineArray)
	{
		////allocate pageable host memory
		dev_Array = (T*)malloc(size * sizeof(T));
		if (NULL == dev_Array) {
			/* Handle error */
			printf( "Dynamic Memory Allocation in Global Kernel failed!\n");
			cudaStatus = cudaErrorMemoryAllocation;
		}
		if (dev_Array != NULL) memset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));
	}
	else
	{
		printf("Cannot allocate unsupported memory\n");	
		cudaStatus  = cudaErrorMemoryAllocation;
		//return cudaStatus;
	}
	
//////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}

template <typename T, int mem_loc> 
	inline  __host__ __device__ T* smartArray( smartSize sizeX, smartSize sizeY) ////, cudaError_t &cudaStatus)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY;

	if (mem_loc == smartHost)
	{
		////allocate pageable host memory
		dev_Array = (T*)malloc(size * sizeof(T));
		if (NULL == dev_Array) {
			/* Handle error */
			printf("Dynamic Memory Allocation on Device failed!\n");
			cudaStatus = cudaErrorMemoryAllocation;
		}
		if (dev_Array != NULL) memset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));
	}
	else if (mem_loc == smartDevice)
	{
		cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
		if (cudaStatus != cudaSuccess) {
			printf("Dynamic Memory Allocation on Device failed!\n");
			//////goto Error;
		}
		if (dev_Array != NULL) cudaMemset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));
	}
	else if (mem_loc == smartPinnedHost) {		

		cudaStatus = cudaMallocHost((void**)&dev_Array, size * sizeof(T));
		if (cudaStatus != cudaSuccess) {
			printf("Dynamic Pinned Memory Allocation on Host failed!\n");
			//////goto Error;
		}
		if (dev_Array != NULL) memset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));
	}
	else if (mem_loc == smartInlineArray)
	{
		////allocate pageable host memory
		dev_Array = (T*)malloc(size * sizeof(T));
		if (NULL == dev_Array) {
			/* Handle error */
			printf( "Dynamic Memory Allocation in Global Kernel failed!\n");
			cudaStatus = cudaErrorMemoryAllocation;
		}
		if (dev_Array != NULL) memset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));
	}
	else
	{
		printf("Cannot allocate unsupported memory\n");	
		cudaStatus  = cudaErrorMemoryAllocation;
		//return cudaStatus;
	}
	
////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}

template <typename T, int mem_loc> 
	inline  __host__ __device__ T* smartArray( smartSize sizeX, smartSize sizeY, smartSize sizeZ) ////, cudaError_t &cudaStatus)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY * sizeZ;

	if (mem_loc == smartHost)
	{
		////allocate pageable host memory
		dev_Array = (T*)malloc(size * sizeof(T));
		if (NULL == dev_Array) {
			/* Handle error */
			printf("Dynamic Memory Allocation on Device failed!\n");
			cudaStatus = cudaErrorMemoryAllocation;
		}
		if (dev_Array != NULL) memset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));
	}
	else if (mem_loc == smartDevice)
	{
		cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
		if (cudaStatus != cudaSuccess) {
			printf("Dynamic Memory Allocation on Device failed!\n");
			//////goto Error;
		}
		if (dev_Array != NULL) cudaMemset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));
	}
	else if (mem_loc == smartPinnedHost) {		

		cudaStatus = cudaMallocHost((void**)&dev_Array, size * sizeof(T));
		if (cudaStatus != cudaSuccess) {
			printf("Dynamic Pinned Memory Allocation on Host failed!\n");
			//////goto Error;
		}
		if (dev_Array != NULL) memset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));
	}
	else if (mem_loc == smartInlineArray)
	{
		////allocate pageable host memory
		dev_Array = (T*)malloc(size * sizeof(T));
		if (NULL == dev_Array) {
			/* Handle error */
			printf( "Dynamic Memory Allocation in Global Kernel failed!\n");
			cudaStatus = cudaErrorMemoryAllocation;
		}
		if (dev_Array != NULL) memset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));
	}
	else
	{
		printf("Cannot allocate unsupported memory\n");	
		cudaStatus  = cudaErrorMemoryAllocation;
		//return cudaStatus;
	}
	
////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}

template <typename T, int mem_loc> 
	inline  __host__ __device__ T* smartArray( smartSize sizeX, smartSize sizeY, smartSize sizeZ, smartSize sizeW) ////, cudaError_t &cudaStatus)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY * sizeZ * sizeW;

	if (mem_loc == smartHost)
	{
		////allocate pageable host memory
		dev_Array = (T*)malloc(size * sizeof(T));
		if (NULL == dev_Array) {
			/* Handle error */
			printf("Dynamic Memory Allocation on Device failed!\n");
			cudaStatus = cudaErrorMemoryAllocation;
		}
		if (dev_Array != NULL) memset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));
	}
	else if (mem_loc == smartDevice)
	{
		cudaStatus = cudaMalloc((void**)&dev_Array, size * sizeof(T));
		if (cudaStatus != cudaSuccess) {
			printf("Dynamic Memory Allocation on Device failed!\n");
			//////goto Error;
		}
		if (dev_Array != NULL) cudaMemset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));
	}
	else if (mem_loc == smartPinnedHost) {		

		cudaStatus = cudaMallocHost((void**)&dev_Array, size * sizeof(T));
		if (cudaStatus != cudaSuccess) {
			printf("Dynamic Pinned Memory Allocation on Host failed!\n");
			//////goto Error;
		}
		if (dev_Array != NULL) memset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));
	}
	else if (mem_loc == smartInlineArray)
	{
		////allocate pageable host memory
		dev_Array = (T*)malloc(size * sizeof(T));
		if (NULL == dev_Array) {
			/* Handle error */
			printf( "Dynamic Memory Allocation in Global Kernel failed!\n");
			cudaStatus = cudaErrorMemoryAllocation;
		}
		if (dev_Array != NULL) memset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));
	}
	else
	{
		printf("Cannot allocate unsupported memory\n");	
		cudaStatus  = cudaErrorMemoryAllocation;
		//return cudaStatus;
	}
	
////Error:
   // cudaFree(dev_Array);
	
	return dev_Array;
}


////overloads that also report the allocation status.
////without these, smartArray<T,loc>(size, cudaStatus) silently converts the
////status to an int and allocates a (size x 0) array.
template <typename T, int mem_loc> 
	inline T* smartArray( smartSize sizeX, cudaError_t &cudaStatus)
{
	T* arr = smartArray<T,mem_loc>(sizeX);
	cudaStatus = (arr != NULL) ? cudaSuccess : cudaErrorMemoryAllocation;
	return arr;
}

template <typename T, int mem_loc> 
	inline T* smartArray( smartSize sizeX, smartSize sizeY, cudaError_t &cudaStatus)
{
	T* arr = smartArray<T,mem_loc>(sizeX, sizeY);
	cudaStatus = (arr != NULL) ? cudaSuccess : cudaErrorMemoryAllocation;
	return arr;
}

template <typename T, int mem_loc> 
	inline T* smartArray( smartSize sizeX, smartSize sizeY, smartSize sizeZ, cudaError_t &cudaStatus)
{
	T* arr = smartArray<T,mem_loc>(sizeX, sizeY, sizeZ);
	cudaStatus = (arr != NULL) ? cudaSuccess : cudaErrorMemoryAllocation;
	return arr;
}

template <typename T, int mem_loc> 
	inline T* smartArray( smartSize sizeX, smartSize sizeY, smartSize sizeZ, smartSize sizeW, cudaError_t &cudaStatus)
{
	T* arr = smartArray<T,mem_loc>(sizeX, sizeY, sizeZ, sizeW);
	cudaStatus = (arr != NULL) ? cudaSuccess : cudaErrorMemoryAllocation;
	return arr;
}

template <typename T> 
	inline __device__ T* smartInlineArrayArray(smartSize sizeX) 
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX;

	{
		////allocatekernel global memory
		dev_Array = (T*)malloc(size * sizeof(T));
		if (NULL == dev_Array) {
			/* Handle error */
			printf( "Dynamic Memory Allocation in Global Kernel failed!\n");
			cudaStatus = cudaErrorMemoryAllocation;
		}
	}
	
	if (dev_Array != NULL) memset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));

	return dev_Array;
}

template <typename T> 
	inline __device__ T* smartInlineArrayArray( smartSize sizeX, smartSize sizeY) ////, cudaError_t &cudaStatus)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY;

	{
		////allocatekernel global memory
		dev_Array = (T*)malloc(size * sizeof(T));
		if (NULL == dev_Array) {
			/* Handle error */
			printf( "Dynamic Memory Allocation in Global Kernel failed!\n");
			cudaStatus = cudaErrorMemoryAllocation;
		}
	}
	
	if (dev_Array != NULL) memset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));


	return dev_Array;
}

template <typename T>
	inline __device__ T* smartInlineArrayArray( smartSize sizeX, smartSize sizeY, smartSize sizeZ) ////, cudaError_t &cudaStatus)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY * sizeZ;

	{
		////allocatekernel global memory
		dev_Array = (T*)malloc(size * sizeof(T));
		if (NULL == dev_Array) {
			/* Handle error */
			printf( "Dynamic Memory Allocation in Global Kernel failed!\n");
			cudaStatus = cudaErrorMemoryAllocation;
		}
	}
	
	if (dev_Array != NULL) memset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));

	return dev_Array;
}

template <typename T>
	inline __device__ T* smartInlineArrayArray( smartSize sizeX, smartSize sizeY, smartSize sizeZ, smartSize sizeW) ////, cudaError_t &cudaStatus)
{
	cudaError_t cudaStatus = cudaSuccess;
	T* dev_Array = 0;	
	smartSize size = (smartSize)sizeX * sizeY * sizeZ * sizeW;

	{
		////allocatekernel global memory
		dev_Array = (T*)malloc(size * sizeof(T));
		if (NULL == dev_Array) {
			/* Handle error */
			printf( "Dynamic Memory Allocation in Global Kernel failed!\n");
			cudaStatus = cudaErrorMemoryAllocation;
		}
	}
	
	if (dev_Array != NULL) memset(dev_Array, _MEMSET_INIT_VAL_, size * sizeof(T));

	return dev_Array;
}


template <typename T> 
	inline __host__ __device__ cudaError_t smartFree(T* dev_mem, int array_type)
	{
		cudaError_t cudaStatus = cudaSuccess;
		if (array_type == smartHost)
		{
			free(dev_mem);
			dev_mem = NULL;
			cudaStatus = cudaSuccess;
			if (dev_mem != NULL) {
				cudaStatus = cudaErrorMemoryAllocation;
				printf("Host Memory Release failed: %s\n", cudaGetErrorString(cudaStatus));
				//////goto Error;
			}
		}
		else if (array_type == smartDevice)
		{
			cudaFree(dev_mem);
			cudaStatus = cudaGetLastError();
			if (cudaStatus != cudaSuccess) {
				printf("Cuda Device Memory Release failed: %s\n", cudaGetErrorString(cudaStatus));
				//////goto Error;
			}
			return cudaStatus;
		}
		else if (array_type == smartPinnedHost)
		{
			cudaFreeHost(dev_mem);
			cudaStatus = cudaGetLastError();
			if (cudaStatus != cudaSuccess) {
				printf("Cuda Host Memory Release failed: %s\n", cudaGetErrorString(cudaStatus));
				//////goto Error;
			}
			return cudaStatus;
		}
		else if (array_type == smartInlineArray)
		{
			cudaStatus = cudaSuccess;
			free(dev_mem);
			dev_mem = NULL;
			return cudaStatus;
		}
		else
		{
			cudaStatus = cudaErrorMemoryAllocation;
			printf("Cuda Host Memory Release failed: %s\n", cudaGetErrorString(cudaStatus));
			return cudaStatus;
		}
		return cudaStatus;
	}

template <typename T> 
	inline cudaError_t  __host__ __device__ smartFree(T* dev_mem, int array_type, cudaError_t &cudaStatus)
	{
		//cudaError_t cudaStatus;
		if (array_type == smartHost)
		{
			free(dev_mem);
			dev_mem = NULL;
			cudaStatus = cudaSuccess;
			if (dev_mem != NULL) {
				cudaStatus = cudaErrorMemoryAllocation;
				printf("Host Memory Release failed: %s\n", cudaGetErrorString(cudaStatus));
				//////goto Error;
			}
		}
		else if (array_type == smartDevice)
		{
			cudaFree(dev_mem);
			cudaStatus = cudaGetLastError();
			if (cudaStatus != cudaSuccess) {
				printf("Cuda Device Memory Release failed: %s\n", cudaGetErrorString(cudaStatus));
				//////goto Error;
			}
			return cudaStatus;
		}
		else if (array_type == smartPinnedHost)
		{
			cudaFreeHost(dev_mem);
			cudaStatus = cudaGetLastError();
			if (cudaStatus != cudaSuccess) {
				printf("Cuda Host Memory Release failed: %s\n", cudaGetErrorString(cudaStatus));
				//////goto Error;
			}
			return cudaStatus;
		}
		else if (array_type == smartInlineArray)
		{
			cudaStatus = cudaSuccess;
			free(dev_mem);
			dev_mem = NULL;
			return cudaStatus;
		}
		else
		{
			cudaStatus = cudaErrorMemoryAllocation;
			printf("Cuda Host Memory Release failed: %s\n", cudaGetErrorString(cudaStatus));
			return cudaStatus;
		}
		return cudaStatus;
	}

template <typename T, int mem_loc> 
//__host__ __device__
class smartArrayWrapper
{
	//friend class smartNavigator< T,  mem_loc>;
private: 
	////pointer to array
	T* dev_arr;
	//const T* dev_arr;

	////array dimensions
	smartSize lengthX;
	smartSize lengthY;
	smartSize lengthZ;
	smartSize lengthW;
	size_t array_size;

	////specialize views
	smartSize vX,vY,vZ,vW; 

	////array wrapper type ////0= host, 1 = device
	////useful for copies
	int array_type;

	////destructor behaviour //// 0 leave array, 1 destroy on scope exit
	bool _global_scope; ////destroy_array_on_scope_exit;
	//bool _is_copy; /////used to control destructor on copy assignment///
	bool _is_cleaned;

	//////increment and decrement operators for navigation of the data array
	//unsigned int idx; /////current location
	//unsigned int ix,iy,iz,iw; ////current index access
	//unsigned int vidx; /////current specialized view location
	//unsigned int vix,viy,viz,viw; ////current index access for views

	//// keeping track of device id for peer to peer memory copy
	int device_id; 
	
	__device__  __host__
	void initializeArray(T* dev=NULL, smartSize lenX=1,smartSize lenY=1,smartSize lenZ=1,smartSize lenW=1, int scope = scopeGlobal ) 
	{
		dev_arr = dev;
		lengthX = lenX;
		lengthY = lenY;
		lengthZ = lenZ;
		lengthW = lenW;
		array_size = lengthX * lengthY * lengthZ * lengthW;

		////initialize views to default dimensions
		vX = 1; vY = 1; vZ = 1; vW = 1;

		////set location type
		array_type = mem_loc;

		////destructor behaviour //// 0 leave array, 1 destroy on scope exit
		_global_scope = (scope != scopeLocal);
		_is_cleaned = (scope == scopeBorrowed); ////nothing to free
		//_is_copy = true;

		////increment operators for navigation
		idx = 0; vidx = 0;
		ix = 0; iy =0; iz = 0; iw = 0;
		vix = 0; viy =0; viz = 0; viw = 0;

		////device id 
#ifdef __CUDA_ARCH__
		device_id = 0; ////not used in kernels
#else
		device_id = __device_id;
#endif

	}
	
	////a view of part of this array that never frees the data
	__device__  __host__
	smartArrayWrapper makeSlice(smartSize offset, smartSize lenX, smartSize lenY, smartSize lenZ, smartSize lenW) const
	{
		smartArrayWrapper part(dev_arr + offset, lenX, lenY, lenZ, lenW, scopeGlobal);
		part._is_cleaned = true;
		part.device_id = device_id;
		return part;
	}

	__device__  __host__
	smartArrayWrapper emptySlice() const
	{
		smartArrayWrapper part((T*)NULL, 0, 0, 0, 0, scopeGlobal);
		part._is_cleaned = true;
		part.device_id = device_id;
		return part;
	}

	__device__  __host__
	bool validSlice(smartSize start, smartSize count, smartSize length) const
	{
		if (dev_arr != NULL && start >= 0 && count >= 0 && start <= length && count <= length - start) {return true;}
		printf("Array not INITIALIZED or slice [start %lld, count %lld] is out of bounds for length %lld\n",start,count,length);
		return false;
	}

	////offsets for the navigation methods, and reads for the peek methods. these never change the current position
	__device__  __host__
	smartSize linearOffset(smartSize i, smartSize j=0, smartSize k=0, smartSize w=0) const
	{
		return i + (smartSize)lengthX * (j + (smartSize)lengthY * (k + (smartSize)lengthZ * w));
	}

	__device__  __host__
	smartSize viewOffset(smartSize i, smartSize j=0, smartSize k=0, smartSize w=0) const
	{
		return i + (smartSize)vX * (j + (smartSize)vY * (k + (smartSize)vZ * w));
	}

	__device__  __host__
	T peekFrom(smartSize position, smartSize offset) const
	{
		smartSize _idx = position + offset;
		if (dev_arr == NULL || _idx < 0 || _idx >= (smartSize)array_size)
		{
			printf("Array not INITIALIZED or peek at Index [%lld] of smart Array is out of bounds\n",_idx);
			return T();
		}
		return dev_arr[_idx];
	}

	////moves for the navigation methods. a move that would leave the array prints a message
	////and keeps the current position. ix...iw and vix...viw follow the position.
	__device__  __host__
	bool validMove(smartSize _idx) const
	{
		if (dev_arr != NULL && _idx >= 0 && _idx < (smartSize)array_size) {return true;}
		printf("Array not INITIALIZED or move to Index [%lld] of smart Array is out of bounds\n",_idx);
		return false;
	}

	__device__  __host__
	bool moveTo(smartSize _idx)
	{
		if (!validMove(_idx)) {return false;}
		idx = _idx;
		ix = _idx % lengthX; _idx /= lengthX;
		iy = _idx % lengthY; _idx /= lengthY;
		iz = _idx % lengthZ;
		iw = _idx / lengthZ;
		return true;
	}

	__device__  __host__
	bool moveViewTo(smartSize _idx)
	{
		if (!validMove(_idx)) {return false;}
		vidx = _idx;
		if (vX > 0 && vY > 0 && vZ > 0)
		{
			vix = _idx % vX; _idx /= vX;
			viy = _idx % vY; _idx /= vY;
			viz = _idx % vZ;
			viw = _idx / vZ;
		}
		return true;
	}

	////the element at a position, or T() if there is none
	__device__  __host__
	T valueAt(smartSize _idx) const
	{
		return (dev_arr != NULL && _idx >= 0 && _idx < (smartSize)array_size) ? dev_arr[_idx] : T();
	}

	__device__  __host__
	cudaError_t inner_copy(T* src_array, int src_type, size_t src_size, int src_device_id)
	{
		cudaError_t cudaStatus = cudaSuccess;
		
		//// size of data to copy, using the least of the 2 to avoid errors
		size_t copySize = ((size_t)getlen() < (size_t)src_size) ? getlen() : src_size;

		if(array_type == smartHost || array_type == smartPinnedHost) ////host -> host/device copies
		{
			if(src_type == smartHost || src_type == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Host<T>(dev_arr,src_array,copySize);
			}
			else if (src_type == smartDevice)
			{
				cudaStatus = smartCopyDevice2Host<T>(dev_arr,src_array,copySize);
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else if (array_type == smartDevice || array_type == smartInlineArray) ////device -> host/device copies
		{
			if(src_type == smartHost || src_type == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Device<T>(dev_arr,src_array,copySize);
			}
			else if (src_type == smartDevice|| src_type == smartInlineArray)
			{
				if (device_id == src_device_id)
				{
					cudaStatus = smartCopyDevice2Device<T>(dev_arr,src_array,copySize);
				}
				else
				{
					cudaStatus = smartCopyDevice2DevicePeer<T>(dev_arr,device_id, src_array,src_device_id, copySize);
				}
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else ////unsupported copy types
		{
			printf("Cannot copy unsupported type\n");	
			cudaStatus = cudaErrorMemoryAllocation;
			return cudaStatus;
		}		
		return cudaStatus;
	}

	

public: 

	////increment and decrement operators for navigation of the data array
	smartSize idx; /////current location
	smartSize ix,iy,iz,iw; ////current index access
	smartSize vidx; /////current specialized view location
	smartSize vix,viy,viz,viw; ////current index access for views


	__device__  __host__
	smartArrayWrapper() 
	{
		initializeArray();		
	}

	__device__  __host__
	smartArrayWrapper(bool global_scope) 
	{
		initializeArray(NULL,1,1,1,1,global_scope);

		//dev_arr = NULL;
		//lengthX = 1;
		//lengthY = 1;
		//lengthZ = 1;
		//lengthW = 1;
		//////initialize views to default dimensions
		//vX = 1; vY = 1; vZ = 1; vW = 1;

		//////set location type
		//array_type = mem_loc;

		//////destructor behaviour //// 0 leave array, 1 destroy on scope exit
		//_global_scope = global_scope;
		//_is_copy = true;
	}


	template <typename B = bool, typename smartOnlyScope<B>::type = 0>
	__device__  __host__
	smartArrayWrapper(T* dev, smartSize lenX, B global_scope = true ) 
	{
		initializeArray(dev,lenX,1,1,1,global_scope);

		//dev_arr = dev;
		//lengthX = lenX;
		//lengthY = 1;
		//lengthZ = 1;
		//lengthW = 1;
		//////initialize views to default dimensions
		//vX = 1; vY = 1; vZ = 1; vW = 1;

		//////set location type
		//array_type = mem_loc;

		//////destructor behaviour //// 0 leave array, 1 destroy on scope exit
		//_global_scope = global_scope;
		//_is_copy = true;
	}

	template <typename N, typename B = bool, typename smartNotBool<N>::type = 0, typename smartOnlyScope<B>::type = 0>
	__device__  __host__
	smartArrayWrapper(T* dev, smartSize lenX,N lenY, B global_scope = true ) 
	{
		initializeArray(dev,lenX,lenY,1,1,global_scope);

		//dev_arr = dev;
		//lengthX = lenX;
		//lengthY = lenY;
		//lengthZ = 1;
		//lengthW = 1;
		//////initialize views to default dimensions
		//vX = 1; vY = 1; vZ = 1; vW = 1;

		//////set location type
		//array_type = mem_loc;

		//////destructor behaviour //// 0 leave array, 1 destroy on scope exit
		//_global_scope = global_scope;
		//_is_copy = true;
	}

	template <typename N, typename B = bool, typename smartNotBool<N>::type = 0, typename smartOnlyScope<B>::type = 0>
	__device__  __host__
	smartArrayWrapper(T* dev, smartSize lenX,smartSize lenY,N lenZ, B global_scope = true ) 
	{
		initializeArray(dev,lenX,lenY,lenZ,1,global_scope);

		//dev_arr = dev;
		//lengthX = lenX;
		//lengthY = lenY;
		//lengthZ = lenZ;
		//lengthW = 1;
		//////initialize views to default dimensions
		//vX = 1; vY = 1; vZ = 1; vW = 1;

		//////set location type
		//array_type = mem_loc;

		//////destructor behaviour //// 0 leave array, 1 destroy on scope exit
		//_global_scope = global_scope;
		//_is_copy = true;
	}

	template <typename N, typename B = bool, typename smartNotBool<N>::type = 0, typename smartOnlyScope<B>::type = 0>
	__device__  __host__
	smartArrayWrapper(T* dev, smartSize lenX,smartSize lenY,smartSize lenZ,N lenW, B global_scope = true ) 
	{
		initializeArray(dev,lenX,lenY,lenZ,lenW,global_scope);

		//dev_arr = dev;
		//lengthX = lenX;
		//lengthY = lenY;
		//lengthZ = lenZ;
		//lengthW = lenW;
		//////initialize views to default dimensions
		//vX = 1; vY = 1; vZ = 1; vW = 1;

		//////set location type
		//array_type = mem_loc;

		//////destructor behaviour //// 0 leave array, 1 destroy on scope exit
		//_global_scope = global_scope;
		//_is_copy = true;
	}	

	////constant version initializers///////
	template <typename B = bool, typename smartOnlyScope<B>::type = 0>
	__device__  __host__
	smartArrayWrapper(const T* dev, smartSize lenX, B global_scope = true ) 
	{
		initializeArray(const_cast<T*>(dev),lenX,1,1,1,(global_scope == scopeBorrowed) ? (int)scopeBorrowed : (int)scopeGlobal);
	}

	template <typename N, typename B = bool, typename smartNotBool<N>::type = 0, typename smartOnlyScope<B>::type = 0>
	__device__  __host__
	smartArrayWrapper(const T* dev, smartSize lenX,N lenY, B global_scope = true ) 
	{
		initializeArray(const_cast<T*>(dev),lenX,lenY,1,1,(global_scope == scopeBorrowed) ? (int)scopeBorrowed : (int)scopeGlobal);
	}

	template <typename N, typename B = bool, typename smartNotBool<N>::type = 0, typename smartOnlyScope<B>::type = 0>
	__device__  __host__
	smartArrayWrapper(const T* dev, smartSize lenX,smartSize lenY,N lenZ, B global_scope = true ) 
	{
		initializeArray(const_cast<T*>(dev),lenX,lenY,lenZ,1,(global_scope == scopeBorrowed) ? (int)scopeBorrowed : (int)scopeGlobal);
	}

	template <typename N, typename B = bool, typename smartNotBool<N>::type = 0, typename smartOnlyScope<B>::type = 0>
	__device__  __host__
	smartArrayWrapper(const T* dev, smartSize lenX,smartSize lenY,smartSize lenZ,N lenW, B global_scope = true ) 
	{
		initializeArray(const_cast<T*>(dev),lenX,lenY,lenZ,lenW,(global_scope == scopeBorrowed) ? (int)scopeBorrowed : (int)scopeGlobal);
	}	
	/////end of const versions //////

	////a copy is a view of the same data: it never frees it, only the original does.
	////this also makes it safe to pass a wrapper by value to functions and kernels.
	__device__  __host__
	smartArrayWrapper(const smartArrayWrapper &other)
		: dev_arr(other.dev_arr),
		lengthX(other.lengthX), lengthY(other.lengthY), lengthZ(other.lengthZ), lengthW(other.lengthW),
		array_size(other.array_size),
		vX(other.vX), vY(other.vY), vZ(other.vZ), vW(other.vW),
		array_type(other.array_type),
		_global_scope(true), _is_cleaned(true),
		device_id(other.device_id),
		idx(other.idx), ix(other.ix), iy(other.iy), iz(other.iz), iw(other.iw),
		vidx(other.vidx), vix(other.vix), viy(other.viy), viz(other.viz), viw(other.viw)
	{
	}

	__device__  __host__
	~smartArrayWrapper()
	{
		if(!_is_cleaned)
		{
			if(!_global_scope )
			{
				_is_cleaned = true;
				//smartFree<T>(*this);
				smartFree<T>(inner_ptr(),array_type);	
				
			}
#ifndef __CUDA_ARCH__
			else if(_global_scope && __clean_globals)
			{
				_is_cleaned = true;
				//smartFree<T>(*this);
				smartFree<T>(inner_ptr(),array_type);	
				
			}
#endif
			
			//_is_copy = false;
		}
	}

	__device__  __host__
	void wrap(smartArrayWrapper<T,mem_loc> &dev ) 
	{
		initializeArray(dev.inner_ptr(),dev.getlenX(),dev.getlenY(),dev.getlenZ(),dev.getlenW(),scopeBorrowed); ////dev still owns the data
	}

	__device__  __host__
	void wrapView(smartArrayWrapper<T,mem_loc> &dev ) 
	{
		initializeArray(dev.inner_ptr(),dev.getViewLenX(),dev.getViewLenY(),dev.getViewLenZ(),dev.getViewLenW(),scopeBorrowed); ////dev still owns the data
	}

	/*

	__device__  __host__
	void wrap(smartArrayWrapper<T,smartHost> dev ) 
	{
		initializeArray(dev.inner_ptr(),dev.getlenX(),.getlenX(),.getlenX(),.getlenX(),dev.getType());
	}

	__device__  __host__
	void wrap(smartArrayWrapper<T,smartPinnedHost> dev ) 
	{
		initializeArray(dev.inner_ptr(),dev.getlenX(),.getlenX(),.getlenX(),.getlenX(),dev.getType());
	}

	__device__  __host__
	void wrap(smartArrayWrapper<T,smartDevice> dev ) 
	{
		initializeArray(dev.inner_ptr(),dev.getlenX(),.getlenX(),.getlenX(),.getlenX(),dev.getType());
	}
	*/

	template <typename B = bool, typename smartOnlyScope<B>::type = 0>
	__device__  __host__
	void wrap(T* dev, smartSize lenX, B global_scope = true ) 
	{
		initializeArray(dev,lenX,1,1,1,global_scope);
	}

	template <typename N, typename B = bool, typename smartNotBool<N>::type = 0, typename smartOnlyScope<B>::type = 0>
	__device__  __host__
	void wrap(T* dev, smartSize lenX,N lenY, B global_scope = true ) 
	{
		initializeArray(dev,lenX,lenY,1,1,global_scope);
	}

	template <typename N, typename B = bool, typename smartNotBool<N>::type = 0, typename smartOnlyScope<B>::type = 0>
	__device__  __host__
	void wrap(T* dev, smartSize lenX,smartSize lenY,N lenZ, B global_scope = true ) 
	{
		initializeArray(dev,lenX,lenY,lenZ,1,global_scope);
	}

	template <typename N, typename B = bool, typename smartNotBool<N>::type = 0, typename smartOnlyScope<B>::type = 0>
	__device__  __host__
	void wrap(T* dev, smartSize lenX,smartSize lenY,smartSize lenZ,N lenW, B global_scope = true ) 
	{
		initializeArray(dev,lenX,lenY,lenZ,lenW,global_scope);
	}

	
	template<typename custom>
	__device__  __host__
	void wrapCustom( custom &other, int global_scope = scopeGlobal ) 
	{
		T* dev = other.inner_ptr();
		smartSize lenX = other.size();
		initializeArray(dev,lenX,1,1,1,global_scope);
	}

	template<typename custom>
	__device__  __host__
	void wrapSTL( custom &other, int = scopeBorrowed ) 
	{
		T* dev = &other[0];
		smartSize lenX = other.size();
		initializeArray(dev,lenX,1,1,1,scopeBorrowed); ////the container always frees its own memory
	}

	/////const versions of the wrap function /////
	template <typename B = bool, typename smartOnlyScope<B>::type = 0>
	__device__  __host__
	void wrap(const T* dev, smartSize lenX, B global_scope = true ) 
	{
		initializeArray(const_cast<T*>(dev),lenX,1,1,1,(global_scope == scopeBorrowed) ? (int)scopeBorrowed : (int)scopeGlobal);
	}

	template <typename N, typename B = bool, typename smartNotBool<N>::type = 0, typename smartOnlyScope<B>::type = 0>
	__device__  __host__
	void wrap(const T* dev, smartSize lenX,N lenY, B global_scope = true ) 
	{
		initializeArray(const_cast<T*>(dev),lenX,lenY,1,1,(global_scope == scopeBorrowed) ? (int)scopeBorrowed : (int)scopeGlobal);
	}

	template <typename N, typename B = bool, typename smartNotBool<N>::type = 0, typename smartOnlyScope<B>::type = 0>
	__device__  __host__
	void wrap(const T* dev, smartSize lenX,smartSize lenY,N lenZ, B global_scope = true ) 
	{
		initializeArray(const_cast<T*>(dev),lenX,lenY,lenZ,1,(global_scope == scopeBorrowed) ? (int)scopeBorrowed : (int)scopeGlobal);
	}

	template <typename N, typename B = bool, typename smartNotBool<N>::type = 0, typename smartOnlyScope<B>::type = 0>
	__device__  __host__
	void wrap(const T* dev, smartSize lenX,smartSize lenY,smartSize lenZ,N lenW, B global_scope = true ) 
	{
		initializeArray(const_cast<T*>(dev),lenX,lenY,lenZ,lenW,(global_scope == scopeBorrowed) ? (int)scopeBorrowed : (int)scopeGlobal);
	}

	//
	//template<typename custom>
	//__device__  __host__
	//void wrapCustom(const custom other, bool global_scope = true ) 
	//{
	//	T* dev = other.inner_ptr();
	//	int lenX = other.size();
	//	initializeArray(const_cast<T*>(dev),lenX,1,1,1,scopeGlobal);
	//	const_cast<const T*>(dev);
	//}

	//template<typename custom>
	//__device__  __host__
	//void wrapSTL(const custom other, bool global_scope = true ) 
	//{
	//	T* dev = &other[0];
	//	int lenX = other.size();
	//	initializeArray(const_cast<T*>(dev),lenX,1,1,1,scopeGlobal);
	//	const_cast<const T*>(dev);
	//}
	//
	/////end of const versions ///////


	template <typename B = bool, typename smartOnlyBool<B>::type = 0>
	__device__  __host__
	T &operator()(smartSize i, B check_bounds = true) 
	{
		if(((i < 0 || i > lengthX-1) || dev_arr==NULL) && check_bounds)
		{
			// Take appropriate action here. This is just a placeholder response.
			printf("Array not INITIALIZED or Index [%lld] of smart Array is out of bounds\n",i);			
			////exit(1);
		}
		//T temp = dev_arr[i];
		idx = i;
		return dev_arr[i];
	}

	template <typename N, typename B = bool, typename smartNotBool<N>::type = 0, typename smartOnlyBool<B>::type = 0>
	__device__  __host__
	T &operator()(smartSize i, N _j, B check_bounds = true)
	{
		smartSize j = _j;
		if((((i < 0 || i > lengthX-1) || (j < 0 || j > lengthY-1))|| dev_arr==NULL) && check_bounds)
		{
			// Take appropriate action here. This is just a placeholder response.
			printf("Array not INITIALIZED or Index [%lld][%lld] of smart Array is out of bounds\n",i,j);			
			////exit(1);
		}
		smartSize _idx = i + j * lengthX;
		idx = _idx;
		return dev_arr[_idx];
	}

	template <typename N, typename B = bool, typename smartNotBool<N>::type = 0, typename smartOnlyBool<B>::type = 0>
	__device__  __host__
	T &operator()(smartSize i, smartSize j, N _k, B check_bounds = true)
	{
		smartSize k = _k;
		if((((i < 0 || i > lengthX-1) || (j < 0 || j > lengthY-1) || (k < 0 || k > lengthZ-1))|| dev_arr==NULL)&& check_bounds)
		{
			// Take appropriate action here. This is just a placeholder response.
			printf("Array not INITIALIZED or Index [%lld][%lld][%lld] of smart Array is out of bounds\n",i,j,k);			
			////exit(1);
		}
		smartSize _idx = i + j * lengthX + k * lengthX * lengthY;
		idx = _idx;
		return dev_arr[_idx];
	}

	template <typename N, typename B = bool, typename smartNotBool<N>::type = 0, typename smartOnlyBool<B>::type = 0>
	__device__  __host__
	T &operator()(smartSize i, smartSize j, smartSize k, N _w, B check_bounds = true)
	{
		smartSize w = _w;
		if(((((i < 0 || i > lengthX-1) || (j < 0 || j > lengthY-1) || (k < 0 || k > lengthZ-1)) ||(w < 0 || w > lengthW-1))|| dev_arr==NULL) && check_bounds)
		{
			// Take appropriate action here. This is just a placeholder response.
			printf("Array not INITIALIZED or Index [%lld][%lld][%lld][%lld] of smart Array is out of bounds\n",i,j,k,w);			
			////exit(1);
		}
		smartSize _idx = i + j * lengthX + k * lengthX * lengthY + w * lengthX * lengthY * lengthZ;
		idx = _idx;
		return dev_arr[_idx];
	}

	__device__  __host__
	T &operator[](smartSize _idx)
	{
		if((_idx < 0 || _idx > lengthX * lengthY * lengthZ * lengthW -1) || dev_arr==NULL)
		{
			// Take appropriate action here. This is just a placeholder response.
			printf("Array not INITIALIZED or Index [%lld] of smart Array is out of bounds\n",_idx);			
			////exit(1);
		}
		idx = _idx;
		return dev_arr[_idx];
	}

//	__device__  __host__
//		T getVal(int _idx) {idx = _idx; return dev_arr[_idx];}
//
//	__device__  __host__
//const T &operator[](int _idx) const
//	{
//		if((idx < 0 || idx > lengthX * lengthY * lengthZ * lengthW -1) || dev_arr==NULL)
//		{
//			// Take appropriate action here. This is just a placeholder response.
//			printf("Array not INITIALIZED or Index [%d] of smart Array is out of bounds\n",idx);			
//			////exit(1);
//		}
//		//idx = _idx;
//		//return dev_arr[_idx];
//		return getVal(_idx);
//	}
//
//	
	__device__  __host__
	cudaError_t operator=(smartArrayWrapper<T,smartDevice> &other)
	{
		cudaError_t cudaStatus = cudaSuccess;
		//other._is_copy = true; ////prevent destructor from deleting array pointer

		//if (this == &other)////check for self assignment
		//{
		//	printf("Cannot self assign\n");	
		//	cudaStatus  = cudaErrorMemoryAllocation;
		//	return cudaStatus;
		//	//////exit(1);			
		//}

		//if(dev_arr == NULL) ////allocate memory if it does not exist
		//{
		//	dev_arr = smartArray<T,mem_loc>(other.getlen(), cudaStatus);
		//	lengthX = other.getlenX();
		//	lengthY = other.getlenY();
		//	lengthZ = other.getlenZ();
		//	lengthW = other.getlenW();
		//}
		
		//// size of data to copy, using the least of the 2 to avoid errors
		size_t copySize = ((size_t)getlen() < (size_t)other.getlen()) ? getlen() : other.getlen();

		if(array_type == smartHost || array_type == smartPinnedHost) ////host -> host/device copies
		{
			if(other.getType() == smartHost || other.getType() == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Host<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else if (other.getType() == smartDevice || other.getType() == smartInlineArray)
			{
				cudaStatus = smartCopyDevice2Host<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else if (array_type == smartDevice || array_type == smartInlineArray) ////device -> host/device copies
		{
			if(other.getType() == smartHost || other.getType() == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Device<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else if (other.getType() == smartDevice || other.getType() == smartInlineArray)
			{
				if (device_id == other.deviceID())
				{
					cudaStatus = smartCopyDevice2Device<T>(dev_arr,other.inner_ptr(),copySize);
				}
				else
				{
					cudaStatus = smartCopyDevice2DevicePeer<T>(dev_arr,device_id, other.inner_ptr(),other.deviceID(), copySize);
				}
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else ////unsupported copy types
		{
			printf("Cannot copy unsupported type\n");	
			cudaStatus = cudaErrorMemoryAllocation;
			return cudaStatus;
		}		
		return cudaStatus;
	}

	__device__  __host__
	cudaError_t operator=(smartArrayWrapper<T,smartHost> &other)
	{
		cudaError_t cudaStatus = cudaSuccess;
		//other._is_copy = true; ////prevent destructor from deleting array pointer

		//if (this == &other)////check for self assignment
		//{
		//	printf("Cannot self assign\n");	
		//	cudaStatus  = cudaErrorMemoryAllocation;
		//	return cudaStatus;
		//	//////exit(1);			
		//}
		
		
		//if(dev_arr == NULL) ////allocate memory if it does not exist
		//{
		//	dev_arr = smartArray<T,mem_loc>(other.getlen(), cudaStatus);
		//	lengthX = other.getlenX();
		//	lengthY = other.getlenY();
		//	lengthZ = other.getlenZ();
		//	lengthW = other.getlenW();
		//}

		//// size of data to copy, using the least of the 2 to avoid errors
		size_t copySize = ((size_t)getlen() < (size_t)other.getlen()) ? getlen() : other.getlen();

		if(array_type == smartHost || array_type == smartPinnedHost) ////host -> host/device copies
		{
			if(other.getType() == smartHost || other.getType() == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Host<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else if (other.getType() == smartDevice || other.getType() == smartInlineArray)
			{
				cudaStatus = smartCopyDevice2Host<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else if (array_type == smartDevice || array_type == smartInlineArray) ////device -> host/device copies
		{
			if(other.getType() == smartHost || other.getType() == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Device<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else if (other.getType() == smartDevice || other.getType() == smartInlineArray)
			{
				if (device_id == other.deviceID())
				{
					cudaStatus = smartCopyDevice2Device<T>(dev_arr,other.inner_ptr(),copySize);
				}
				else
				{
					cudaStatus = smartCopyDevice2DevicePeer<T>(dev_arr,device_id, other.inner_ptr(),other.deviceID(), copySize);
				}
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else ////unsupported copy types
		{
			printf("Cannot copy unsupported type\n");	
			cudaStatus = cudaErrorMemoryAllocation;
			return cudaStatus;
		}		
		
		return cudaStatus;
	}

	__device__  __host__
	cudaError_t operator=(smartArrayWrapper<T,smartPinnedHost> &other)
	{
		cudaError_t cudaStatus = cudaSuccess;
		//other._is_copy = true; ////prevent destructor from deleting array pointer

		//if (this == &other)////check for self assignment
		//{
		//	printf("Cannot self assign\n");	
		//	cudaStatus  = cudaErrorMemoryAllocation;
		//	return cudaStatus;
		//	//////exit(1);			
		//}
		
		
		//if(dev_arr == NULL) ////allocate memory if it does not exist
		//{
		//	dev_arr = smartArray<T,mem_loc>(other.getlen(), cudaStatus);
		//	lengthX = other.getlenX();
		//	lengthY = other.getlenY();
		//	lengthZ = other.getlenZ();
		//	lengthW = other.getlenW();
		//}

		//// size of data to copy, using the least of the 2 to avoid errors
		size_t copySize = ((size_t)getlen() < (size_t)other.getlen()) ? getlen() : other.getlen();

		if(array_type == smartHost || array_type == smartPinnedHost) ////host -> host/device copies
		{
			if(other.getType() == smartHost || other.getType() == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Host<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else if (other.getType() == smartDevice || other.getType() == smartInlineArray)
			{
				cudaStatus = smartCopyDevice2Host<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else if (array_type == smartDevice || array_type == smartInlineArray) ////device -> host/device copies
		{
			if(other.getType() == smartHost || other.getType() == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Device<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else if (other.getType() == smartDevice || other.getType() == smartInlineArray)
			{
				if (device_id == other.deviceID())
				{
					cudaStatus = smartCopyDevice2Device<T>(dev_arr,other.inner_ptr(),copySize);
				}
				else
				{
					cudaStatus = smartCopyDevice2DevicePeer<T>(dev_arr,device_id, other.inner_ptr(),other.deviceID(), copySize);
				}
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else ////unsupported copy types
		{
			printf("Cannot copy unsupported type\n");	
			cudaStatus = cudaErrorMemoryAllocation;
			return cudaStatus;
		}		
		
		return cudaStatus;
	}

	__device__  __host__
	cudaError_t operator=(smartArrayWrapper<T,smartInlineArray> &other)
	{
		cudaError_t cudaStatus = cudaSuccess;
		//other._is_copy = true; ////prevent destructor from deleting array pointer

		//if (this == &other)////check for self assignment
		//{
		//	printf("Cannot self assign\n");	
		//	cudaStatus  = cudaErrorMemoryAllocation;
		//	return cudaStatus;
		//	//////exit(1);			
		//}
		
		
		//if(dev_arr == NULL) ////allocate memory if it does not exist
		//{
		//	dev_arr = smartArray<T,mem_loc>(other.getlen(), cudaStatus);
		//	lengthX = other.getlenX();
		//	lengthY = other.getlenY();
		//	lengthZ = other.getlenZ();
		//	lengthW = other.getlenW();
		//}

		//// size of data to copy, using the least of the 2 to avoid errors
		size_t copySize = ((size_t)getlen() < (size_t)other.getlen()) ? getlen() : other.getlen();

		if(array_type == smartHost || array_type == smartPinnedHost) ////host -> host/device copies
		{
			if(other.getType() == smartHost || other.getType() == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Host<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else if (other.getType() == smartDevice || other.getType() == smartInlineArray)
			{
				cudaStatus = smartCopyDevice2Host<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else if (array_type == smartDevice || array_type == smartInlineArray) ////device -> host/device copies
		{
			if(other.getType() == smartHost || other.getType() == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Device<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else if (other.getType() == smartDevice || other.getType() == smartInlineArray)
			{
				if (device_id == other.deviceID())
				{
					cudaStatus = smartCopyDevice2Device<T>(dev_arr,other.inner_ptr(),copySize);
				}
				else
				{
					cudaStatus = smartCopyDevice2DevicePeer<T>(dev_arr,device_id, other.inner_ptr(),other.deviceID(), copySize);
				}
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else ////unsupported copy types
		{
			printf("Cannot copy unsupported type\n");	
			cudaStatus = cudaErrorMemoryAllocation;
			return cudaStatus;
		}		
		
		return cudaStatus;
	}


template <typename custom>
	//__device__  __host__
	cudaError_t operator=(custom &other)
	{
		cudaError_t cudaStatus = cudaSuccess;
		//// size of data to copy, using the least of the 2 to avoid errors
		T* arr = &other[0];
		smartSize size = other.size();
		int type = smartHost;
		int dev_id = 0; //// __device_id; //// global device id

		size_t copySize = ((size_t)getlen() < (size_t)size) ? getlen() : size;

		if(array_type == smartHost || array_type == smartPinnedHost) ////host -> host/device copies
		{
			if(type == smartHost || array_type == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Host<T>(dev_arr,arr,copySize);
			}
			else if (type == smartDevice || type == smartInlineArray)
			{
				if (device_id == dev_id)
				{
					cudaStatus = smartCopyDevice2Device<T>(dev_arr,arr,copySize);
				}
				else
				{
					cudaStatus = smartCopyDevice2DevicePeer<T>(dev_arr,device_id, arr,dev_id, copySize);
				}
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else if (array_type == smartDevice || array_type == smartInlineArray) ////device -> host/device copies
		{
			if(type == smartHost || array_type == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Device<T>(dev_arr,arr,copySize);
			}
			else if (type == smartDevice || type == smartInlineArray)
			{
				if (device_id == dev_id)
				{
					cudaStatus = smartCopyDevice2Device<T>(dev_arr,arr,copySize);
				}
				else
				{
					cudaStatus = smartCopyDevice2DevicePeer<T>(dev_arr,device_id, arr, dev_id, copySize);
				}
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else ////unsupported copy types
		{
			printf("Cannot copy unsupported type\n");	
			cudaStatus = cudaErrorMemoryAllocation;
			return cudaStatus;
		}		
		return cudaStatus;
	}

	
	//////NAVIGATION ///////
	////increment and decrement operators
	__device__  __host__
	T &operator++()
	{
		moveTo(idx + 1);
		return dev_arr[idx];
	}

	__device__  __host__
	T operator++(int)
	{
		moveTo(idx + 1);
		return valueAt(idx);
	}

	__device__  __host__
	T &operator--()
	{
		moveTo(idx - 1);
		return dev_arr[idx];
	}

	__device__  __host__
	T operator--(int)
	{
		moveTo(idx - 1);
		return valueAt(idx);
	}

	//////smartArrayWrapper.At() Implementations //////
	__device__  __host__
	T &at(smartSize i) 
	{		
		return operator()(i);
	}

	__device__  __host__
	T &at(smartSize i, smartSize j)
	{
		return operator()(i,j);
	}

	__device__  __host__
	T &at(smartSize i, smartSize j, smartSize k)
	{
		return operator()(i,j,k);
	}

	__device__  __host__
	T &at(smartSize i, smartSize j, smartSize k, smartSize w)
	{
		return operator()(i,j,k,w);
	}



	////PEEK, ADVANCE, SEEK
	__device__  __host__
	T peek(smartSize adv = 1) ////view data from advance without moving current index position
	{
		return peekFrom(idx, adv);			
	}

	__device__  __host__
	T adv(smartSize adv = 1) //// advance adv steps from current index position////
	{
		moveTo(idx + adv);
		return valueAt(idx);
	}

	__device__  __host__
	T seek(smartSize adv = 1) //// move current index position////
	{
		moveTo(adv);
		return valueAt(idx);
	}

	/////4 DIMENSIONAL SEEK,PEEK, ADVANCE
	__device__  __host__
	T seek4(smartSize i) //// move current index position////
	{
		moveTo(linearOffset(i));
		return valueAt(idx);
	}

	__device__  __host__
	T seek4(smartSize i, smartSize j) //// move current index position////
	{
		moveTo(linearOffset(i, j));
		return valueAt(idx);
	}

	__device__  __host__
	T seek4(smartSize i, smartSize j, smartSize k) //// move current index position////
	{
		moveTo(linearOffset(i, j, k));
		return valueAt(idx);
	}

	__device__  __host__
	T seek4(smartSize i, smartSize j, smartSize k, smartSize w) //// move current index position////
	{
		moveTo(linearOffset(i, j, k, w));
		return valueAt(idx);
	}

	__device__  __host__
	T* seek4_ref(smartSize i, smartSize j, smartSize k, smartSize w) //// move current index position////
	{
		return moveTo(linearOffset(i, j, k, w)) ? &dev_arr[idx] : NULL;
	}

	////4D advance
	__device__  __host__
	T adv4(smartSize i) //// move current index position////
	{
		moveTo(idx + linearOffset(i));
		return valueAt(idx);
	}

	__device__  __host__
	T adv4(smartSize i, smartSize j) //// move current index position////
	{
		moveTo(idx + linearOffset(i, j));
		return valueAt(idx);
	}

	__device__  __host__
	T adv4(smartSize i, smartSize j, smartSize k) //// move current index position////
	{
		moveTo(idx + linearOffset(i, j, k));
		return valueAt(idx);
	}

	__device__  __host__
	T adv4(smartSize i, smartSize j, smartSize k, smartSize w) //// move current index position////
	{
		moveTo(idx + linearOffset(i, j, k, w));
		return valueAt(idx);
	}

	__device__  __host__
	T* adv4_ref(smartSize i, smartSize j, smartSize k, smartSize w) //// move current index position////
	{
		return moveTo(idx + linearOffset(i, j, k, w)) ? &dev_arr[idx] : NULL;
	}

	////4D Peek
	__device__  __host__
	T peek4(smartSize i) ////view data without moving current index position
	{
		return peekFrom(idx, linearOffset(i));			
	}

	__device__  __host__
	T peek4(smartSize i, smartSize j) ////view data without moving current index position
	{
		return peekFrom(idx, linearOffset(i, j));			
	}

	__device__  __host__
	T peek4(smartSize i, smartSize j, smartSize k) ////view data without moving current index position
	{
		return peekFrom(idx, linearOffset(i, j, k));			
	}

	__device__  __host__
	T peek4(smartSize i, smartSize j, smartSize k, smartSize w) ////view data without moving current index position
	{
		return peekFrom(idx, linearOffset(i, j, k, w));			
	}


	////return current index position
	__device__  __host__
	smartSize pos()
	{		
		return idx;			
	}

	/////specialized views section for navigation
	__device__  __host__
	smartSize vpos()
	{		
		return vidx;			
	}

	__device__  __host__
	T vpeek(smartSize adv = 1) ////view data from advance without moving current index position
	{
		return peekFrom(vidx, adv);			
	}

	__device__  __host__
	T vadv(smartSize adv = 1) //// advance adv steps from current index position////
	{
		moveViewTo(vidx + adv);
		return valueAt(vidx);
	}

	__device__  __host__
	T vseek(smartSize adv = 1) //// move current index position////
	{
		moveViewTo(adv);
		return valueAt(vidx);
	}

	__device__  __host__
	T vadv4(smartSize i, smartSize j=0, smartSize k=0, smartSize w=0) //// move current index position////
	{
		moveViewTo(vidx + viewOffset(i, j, k, w));
		return valueAt(vidx);
	}

	__device__  __host__
	T vseek4(smartSize i, smartSize j, smartSize k, smartSize w) //// move current index position////
	{
		moveViewTo(viewOffset(i, j, k, w));
		return valueAt(vidx);
	}

	__device__  __host__
	T vpeek4(smartSize i, smartSize j=0, smartSize k=0, smartSize w=0) ////view data without moving current view position
	{
		return peekFrom(vidx, viewOffset(i, j, k, w));			
	}


	//__device__  __host__ ////original copy engine
	//cudaError_t copy(smartArrayWrapper other)
	//{
	//	cudaError_t cudaStatus;
	//	if (this == &other) ////check for self assignment
	//	{
	//		printf("Cannot self assign\n");	
	//		cudaStatus  = cudaErrorMemoryAllocation;
	//		return cudaStatus;
	//		//////exit(1);			
	//	}
	//	
	//	//// size of data to copy, using the least of the 2 to avoid errors
	//	unsigned int copySize = ((size_t)getlen() < (size_t)other.getlen()) ? getlen() : other.getlen();
	//	if(array_type == smartHost) ////host -> host/device copies
	//	{
	//		if(other.getType() == smartHost)
	//		{
	//			cudaStatus = smartCopyHost2Host<T>(dev_arr,other.inner_ptr(),copySize);
	//		}
	//		else if (other.getType() == smartDevice)
	//		{
	//			cudaStatus = smartCopyHost2Device<T>(dev_arr,other.inner_ptr(),copySize);
	//		}
	//		else
	//		{
	//			////unsupported copy types
	//			printf("Cannot copy unsupported type\n");	
	//			cudaStatus  = cudaErrorMemoryAllocation;
	//			return cudaStatus;
	//		}
	//	}
	//	else if (array_type == smartDevice) ////device -> host/device copies
	//	{
	//		if(other.getType() == smartHost)
	//		{
	//			cudaStatus = smartCopyDevice2Host<T>(dev_arr,other.inner_ptr(),copySize);
	//		}
	//		else if (other.getType() == smartDevice)
	//		{
	//			cudaStatus = smartCopyDevice2Device<T>(dev_arr,other.inner_ptr(),copySize);
	//		}
	//		else
	//		{
	//			////unsupported copy types
	//			printf("Cannot copy unsupported type\n");	
	//			cudaStatus  = cudaErrorMemoryAllocation;
	//			return cudaStatus;
	//		}
	//	}
	//	else ////unsupported copy types
	//	{
	//		printf("Cannot copy unsupported type\n");	
	//		cudaStatus  = cudaErrorMemoryAllocation;
	//		return cudaStatus;
	//	}
	//	
	//	
	//	return cudaStatus;
	//}

	__device__  __host__
	cudaError_t copy(smartArrayWrapper<T,smartDevice> &other)
	{
		cudaError_t cudaStatus = cudaSuccess;
		//other._is_copy = true; ////prevent destructor from deleting array pointer

		//if (this == &other)////check for self assignment
		//{
		//	printf("Cannot self assign\n");	
		//	cudaStatus  = cudaErrorMemoryAllocation;
		//	return cudaStatus;
		//	//////exit(1);			
		//}

		//if(dev_arr == NULL) ////allocate memory if it does not exist
		//{
		//	dev_arr = smartArray<T,mem_loc>(other.getlen(), cudaStatus);
		//	lengthX = other.getlenX();
		//	lengthY = other.getlenY();
		//	lengthZ = other.getlenZ();
		//	lengthW = other.getlenW();
		//}
		
		//// size of data to copy, using the least of the 2 to avoid errors
		size_t copySize = ((size_t)getlen() < (size_t)other.getlen()) ? getlen() : other.getlen();

		if(array_type == smartHost || array_type == smartPinnedHost) ////host -> host/device copies
		{
			if(other.getType() == smartHost || other.getType() == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Host<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else if (other.getType() == smartDevice || other.getType() == smartInlineArray)
			{
				cudaStatus = smartCopyDevice2Host<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else if (array_type == smartDevice || array_type == smartInlineArray) ////device -> host/device copies
		{
			if(other.getType() == smartHost || other.getType() == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Device<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else if (other.getType() == smartDevice || other.getType() == smartInlineArray)
			{
				cudaStatus = smartCopyDevice2Device<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else ////unsupported copy types
		{
			printf("Cannot copy unsupported type\n");	
			cudaStatus = cudaErrorMemoryAllocation;
			return cudaStatus;
		}		
		return cudaStatus;
	}

	__device__  __host__
	cudaError_t copy(smartArrayWrapper<T,smartHost> &other)
	{
		cudaError_t cudaStatus = cudaSuccess;
		//other._is_copy = true; ////prevent destructor from deleting array pointer

		//if (this == &other)////check for self assignment
		//{
		//	printf("Cannot self assign\n");	
		//	cudaStatus  = cudaErrorMemoryAllocation;
		//	return cudaStatus;
		//	//////exit(1);			
		//}
		
		
		//if(dev_arr == NULL) ////allocate memory if it does not exist
		//{
		//	dev_arr = smartArray<T,mem_loc>(other.getlen(), cudaStatus);
		//	lengthX = other.getlenX();
		//	lengthY = other.getlenY();
		//	lengthZ = other.getlenZ();
		//	lengthW = other.getlenW();
		//}

		//// size of data to copy, using the least of the 2 to avoid errors
		size_t copySize = ((size_t)getlen() < (size_t)other.getlen()) ? getlen() : other.getlen();

		if(array_type == smartHost || array_type == smartPinnedHost) ////host -> host/device copies
		{
			if(other.getType() == smartHost || other.getType() == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Host<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else if (other.getType() == smartDevice || other.getType() == smartInlineArray)
			{
				cudaStatus = smartCopyDevice2Host<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else if (array_type == smartDevice || array_type == smartInlineArray) ////device -> host/device copies
		{
			if(other.getType() == smartHost || other.getType() == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Device<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else if (other.getType() == smartDevice || other.getType() == smartInlineArray)
			{
				cudaStatus = smartCopyDevice2Device<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else ////unsupported copy types
		{
			printf("Cannot copy unsupported type\n");	
			cudaStatus = cudaErrorMemoryAllocation;
			return cudaStatus;
		}		
		
		return cudaStatus;
	}

	__device__  __host__
	cudaError_t copy(smartArrayWrapper<T,smartPinnedHost> &other)
	{
		cudaError_t cudaStatus = cudaSuccess;
		//other._is_copy = true; ////prevent destructor from deleting array pointer

		//if (this == &other)////check for self assignment
		//{
		//	printf("Cannot self assign\n");	
		//	cudaStatus  = cudaErrorMemoryAllocation;
		//	return cudaStatus;
		//	//////exit(1);			
		//}
		
		
		//if(dev_arr == NULL) ////allocate memory if it does not exist
		//{
		//	dev_arr = smartArray<T,mem_loc>(other.getlen(), cudaStatus);
		//	lengthX = other.getlenX();
		//	lengthY = other.getlenY();
		//	lengthZ = other.getlenZ();
		//	lengthW = other.getlenW();
		//}

		//// size of data to copy, using the least of the 2 to avoid errors
		size_t copySize = ((size_t)getlen() < (size_t)other.getlen()) ? getlen() : other.getlen();

		if(array_type == smartHost || array_type == smartPinnedHost) ////host -> host/device copies
		{
			if(other.getType() == smartHost || other.getType() == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Host<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else if (other.getType() == smartDevice || other.getType() == smartInlineArray)
			{
				cudaStatus = smartCopyDevice2Host<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else if (array_type == smartDevice || array_type == smartInlineArray) ////device -> host/device copies
		{
			if(other.getType() == smartHost || other.getType() == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Device<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else if (other.getType() == smartDevice || other.getType() == smartInlineArray)
			{
				cudaStatus = smartCopyDevice2Device<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else ////unsupported copy types
		{
			printf("Cannot copy unsupported type\n");	
			cudaStatus = cudaErrorMemoryAllocation;
			return cudaStatus;
		}		
		
		
		return cudaStatus;
	}

		__device__  __host__
	cudaError_t copy(smartArrayWrapper<T,smartInlineArray> &other)
	{
		cudaError_t cudaStatus = cudaSuccess;
		//other._is_copy = true; ////prevent destructor from deleting array pointer

		//if (this == &other)////check for self assignment
		//{
		//	printf("Cannot self assign\n");	
		//	cudaStatus  = cudaErrorMemoryAllocation;
		//	return cudaStatus;
		//	//////exit(1);			
		//}
		
		
		//if(dev_arr == NULL) ////allocate memory if it does not exist
		//{
		//	dev_arr = smartArray<T,mem_loc>(other.getlen(), cudaStatus);
		//	lengthX = other.getlenX();
		//	lengthY = other.getlenY();
		//	lengthZ = other.getlenZ();
		//	lengthW = other.getlenW();
		//}

		//// size of data to copy, using the least of the 2 to avoid errors
		size_t copySize = ((size_t)getlen() < (size_t)other.getlen()) ? getlen() : other.getlen();

		if(array_type == smartHost || array_type == smartPinnedHost) ////host -> host/device copies
		{
			if(other.getType() == smartHost || other.getType() == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Host<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else if (other.getType() == smartDevice || other.getType() == smartInlineArray)
			{
				cudaStatus = smartCopyDevice2Host<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else if (array_type == smartDevice || array_type == smartInlineArray) ////device -> host/device copies
		{
			if(other.getType() == smartHost || other.getType() == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Device<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else if (other.getType() == smartDevice || other.getType() == smartInlineArray)
			{
				cudaStatus = smartCopyDevice2Device<T>(dev_arr,other.inner_ptr(),copySize);
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else ////unsupported copy types
		{
			printf("Cannot copy unsupported type\n");	
			cudaStatus = cudaErrorMemoryAllocation;
			return cudaStatus;
		}		
		
		
		return cudaStatus;
	}


	__device__  __host__
	cudaError_t copy(T* other, size_t other_size, int other_array_type = 1)
	{
		cudaError_t cudaStatus = cudaSuccess;
		//if (this != &other)
		//{
		//	printf("Cannot copy unsupported type\n");	
		//	cudaStatus != cudaSuccess;
		//	return cudaStatus;
		//	//////exit(1);			
		//}
		
		//// size of data to copy, using the least of the 2 to avoid errors
		size_t copySize = ((size_t)getlen() < (size_t)other_size) ? getlen() : other_size;

		if(array_type == smartHost || array_type == smartPinnedHost) ////host -> host/device copies
		{
			if(other_array_type == smartHost || other_array_type == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Host<T>(dev_arr,other,copySize);
			}
			else if (other_array_type == smartDevice || other_array_type == smartInlineArray)
			{
				cudaStatus = smartCopyDevice2Host<T>(dev_arr,other,copySize);
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else if (array_type == smartDevice || array_type == smartInlineArray) ////device -> host/device copies
		{
			if(other_array_type == smartHost || other_array_type == smartPinnedHost)
			{
				cudaStatus = smartCopyHost2Device<T>(dev_arr,other,copySize);
			}
			else if (other_array_type == smartDevice || other_array_type == smartInlineArray)
			{
				cudaStatus = smartCopyDevice2Device<T>(dev_arr,other,copySize);
			}
			else
			{
				////unsupported copy types
				printf("Cannot copy unsupported type\n");	
				cudaStatus = cudaErrorMemoryAllocation;
				return cudaStatus;
			}
		}
		else ////unsupported copy types
		{
			printf("Cannot copy unsupported type\n");	
			cudaStatus = cudaErrorMemoryAllocation;
			return cudaStatus;
		}		
		
		
		return cudaStatus;
	}

	__device__  __host__
	cudaError_t destroy()
	{
		cudaError_t cudaStatus = cudaSuccess;
		//cudaStatus = smartFree<T>(*this);	
		if (!_is_cleaned) ////copies and slices do not own the data
		{
			cudaStatus = smartFree<T>(inner_ptr(),array_type);	
		}
		initializeArray();
		return cudaStatus;
	}
	
	// Return the pointer to the array.
	__device__  __host__
	T* inner_ptr() { return dev_arr; }
	__device__  __host__
	T* &inner_ptr_ref() { return dev_arr; }

	// Return the location of the array.
	__device__  __host__
	int getType() { return array_type; }

	// Return the length of the array.
	//__device__  __host__
	//size_t size() { return lengthX * lengthY * lengthZ * lengthW; }

	__device__  __host__
	size_t size() { return lengthX * lengthY * lengthZ * lengthW; }
	
	__device__  __host__
	smartSize getlen(int _index = -1) 
	{
		smartSize len = 0;
		switch (_index)
		{
		case 0:
			len = getlenX();
			break;
		case 1:
			len = getlenY();
			break;
		case 2:
			len = getlenZ();
			break;
		case 3:
			len = getlenW();
			break;

		default:
			len = lengthX * lengthY * lengthZ * lengthW; 
			break;
		}
		
		return len;
	}


	__device__  __host__
	smartSize getlenX() { return lengthX; }
	__device__  __host__
	smartSize getlenY() { return lengthY; }
	__device__  __host__
	smartSize getlenZ() { return lengthZ; }
	__device__  __host__
	smartSize getlenW() { return lengthW; }

	__device__  __host__
	int deviceID() { return device_id; }

	// Specialized views of the array.
	__device__  __host__
	smartSize getViewLen(int _index = -1) 
	{
		smartSize len = 0;
		switch (_index)
		{
		case 0:
			len = getViewLenX();
			break;
		case 1:
			len = getViewLenY();
			break;
		case 2:
			len = getViewLenZ();
			break;
		case 3:
			len = getViewLenW();
			break;

		default:
			len = getViewLenX() * getViewLenY() * getViewLenZ() * getViewLenW(); 
			break;
		}
		
		return len;
	}

	__device__  __host__
	smartSize getViewLenX() { return vX; }
	__device__  __host__
	smartSize getViewLenY() { return vY; }
	__device__  __host__
	smartSize getViewLenZ() { return vZ; }
	__device__  __host__
	smartSize getViewLenW() { return vW; }

	__device__  __host__
	bool setViewDim(smartSize X = 1, smartSize Y = 1, smartSize Z = 1, smartSize W = 1 ) 
	{ 
		bool setSuccess = true;
		if (X < 0) {setSuccess = false; return setSuccess;}
		if (Y < 0) {setSuccess = false; return setSuccess;}
		if (Z < 0) {setSuccess = false; return setSuccess;}
		if (W < 0) {setSuccess = false; return setSuccess;}

		if((X * Y * Z * W >= 0) && (X * Y * Z * W <= lengthX * lengthY * lengthZ * lengthW))
		{
			vX = X; vY = Y; vZ = Z; vW = W;
			setSuccess = true;
		}
		else
		{
			setSuccess = false; ////set view failed
		}

		return setSuccess;
	}

	__device__  __host__
	T viewAt_1D(smartSize i)
	{
		if(i < 0 || i > vX * vY * vZ * vW -1) 
		{
			// Take appropriate action here. This is just a placeholder response.
			printf("View Index [%lld] of smart Array is out of bounds\n",i);			
			////exit(1);
		}
		vidx = i;
		return dev_arr[i];
	}

	__device__  __host__
	T viewAt_2D(smartSize i, smartSize j)
	{
		if((i < 0 || i > vX-1) || (j < 0 || j > vY-1))
		{
			// Take appropriate action here. This is just a placeholder response.
			printf("View Index [%lld][%lld] of smart Array is out of bounds\n",i,j);			
			////exit(1);
		}
		smartSize _idx = i + j * vX;
		vidx = _idx;
		return dev_arr[_idx];
	}

	__device__  __host__
	T viewAt_3D(smartSize i, smartSize j, smartSize k)
	{
		if((i < 0 || i > vX-1) || (j < 0 || j > vY-1) || (k < 0 || k > vZ-1))
		{
			// Take appropriate action here. This is just a placeholder response.
			printf("View Index [%lld][%lld][%lld] of smart Array is out of bounds\n",i,j,k);			
			////exit(1);
		}
		smartSize _idx = i + j * vX + k * vX * vY;
		vidx = _idx;
		return dev_arr[_idx];
	}

	__device__  __host__
	T viewAt_4D(smartSize i, smartSize j, smartSize k, smartSize w)
	{
		if(((i < 0 || i > vX-1) || (j < 0 || j > vY-1) || (k < 0 || k > vZ-1)) ||(w < 0 || w > vW-1))
		{
			// Take appropriate action here. This is just a placeholder response.
			printf("View Index [%lld][%lld][%lld][%lld] of smart Array is out of bounds\n",i,j,k,w);			
			////exit(1);
		}
		smartSize _idx = i + j * vX + k * vX * vY + w * vX * vY * vZ;
		vidx = _idx;
		return dev_arr[_idx];
	}

	__device__  __host__
	T viewAt(smartSize i, smartSize j=0, smartSize k=0, smartSize w=0)
	{
		if(((i < 0 || i > vX-1) || (j < 0 || j > vY-1) || (k < 0 || k > vZ-1)) ||(w < 0 || w > vW-1))
		{
			// Take appropriate action here. This is just a placeholder response.
			printf("View Index [%lld][%lld][%lld][%lld] of smart Array is out of bounds\n",i,j,k,w);			
			////exit(1);
		}
		smartSize _idx = i + j * vX + k * vX * vY + w * vX * vY * vZ;
		vidx = _idx;
		return dev_arr[_idx];
	}

	//////////////////////SLICES /////////////////////////////
	////slice, sliceY, sliceZ and sliceW return a view of the same data: nothing is copied, writing to the
	////slice changes this array, and the slice must not be used after this array is freed.
	////an invalid range prints a message and returns an empty wrapper (inner_ptr() is NULL, getlen() is 0).

	////count elements in memory order, as a 1D array
	__device__  __host__
	smartArrayWrapper slice(smartSize start, smartSize count) const
	{
		if (!validSlice(start, count, (smartSize)array_size)) {return emptySlice();}
		return makeSlice(start, count, 1, 1, 1);
	}

	////count rows of a 2D array
	__device__  __host__
	smartArrayWrapper sliceY(smartSize start, smartSize count) const
	{
		if (lengthZ != 1 || lengthW != 1)
		{
			printf("sliceY needs a 2D array. Use copySlice for parts of 3D and 4D arrays\n");
			return emptySlice();
		}
		if (!validSlice(start, count, lengthY)) {return emptySlice();}
		return makeSlice((smartSize)start * lengthX, lengthX, count, 1, 1);
	}

	////count planes of a 3D array
	__device__  __host__
	smartArrayWrapper sliceZ(smartSize start, smartSize count) const
	{
		if (lengthW != 1)
		{
			printf("sliceZ needs a 3D array. Use copySlice for parts of 4D arrays\n");
			return emptySlice();
		}
		if (!validSlice(start, count, lengthZ)) {return emptySlice();}
		return makeSlice((smartSize)start * lengthX * lengthY, lengthX, lengthY, count, 1);
	}

	////count 3D volumes of a 4D array
	__device__  __host__
	smartArrayWrapper sliceW(smartSize start, smartSize count) const
	{
		if (!validSlice(start, count, lengthW)) {return emptySlice();}
		return makeSlice((smartSize)start * lengthX * lengthY * lengthZ, lengthX, lengthY, lengthZ, count);
	}

	////copies any 1D to 4D box to the start of dest, without gaps: element (i,j,k,w) of the box goes to
	////i + countX * (j + countY * (k + countZ * w)). dest can be in host, pinned or device memory.
	////nothing is copied if the box is out of bounds or dest is too small.
	template <int dest_loc>
	__host__
	cudaError_t copySlice(smartArrayWrapper<T,dest_loc> &dest, smartSize startX, smartSize countX, smartSize startY = 0, smartSize countY = 1,
		smartSize startZ = 0, smartSize countZ = 1, smartSize startW = 0, smartSize countW = 1) const
	{
		if (!validSlice(startX, countX, lengthX) || !validSlice(startY, countY, lengthY)
			|| !validSlice(startZ, countZ, lengthZ) || !validSlice(startW, countW, lengthW)) {return cudaErrorInvalidValue;}

		size_t count = (size_t)countX * countY * countZ * countW;
		if (count == 0) {return cudaSuccess;}
		if (dest.inner_ptr() == NULL || count > (size_t)dest.getlen())
		{
			printf("copySlice needs a destination with at least %llu elements\n",(unsigned long long)count);
			return cudaErrorInvalidValue;
		}
		if (mem_loc == smartInlineArray || dest_loc == smartInlineArray)
		{
			printf("Cannot copy unsupported type\n");
			return cudaErrorInvalidValue;
		}

		cudaMemcpy3DParms parms = {0};
		parms.srcPos = make_cudaPos(startX * sizeof(T), startY, startZ);
		parms.extent = make_cudaExtent(countX * sizeof(T), countY, countZ);
		if (mem_loc == smartDevice) {parms.kind = (dest_loc == smartDevice) ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;}
		else {parms.kind = (dest_loc == smartDevice) ? cudaMemcpyHostToDevice : cudaMemcpyHostToHost;}

		for (smartSize w = 0; w < countW; w++)
		{
			T* from = dev_arr + (size_t)lengthX * lengthY * lengthZ * (startW + w);
			T* to = dest.inner_ptr() + (size_t)countX * countY * countZ * w;
			parms.srcPtr = make_cudaPitchedPtr(from, lengthX * sizeof(T), lengthX, lengthY);
			parms.dstPtr = make_cudaPitchedPtr(to, countX * sizeof(T), countX, countY);
			cudaError_t cudaStatus = cudaMemcpy3D(&parms);
			if (cudaStatus != cudaSuccess) {
				printf("copySlice failed: %s\n", cudaGetErrorString(cudaStatus));
				return cudaStatus;
			}
		}
		return cudaSuccess;
	}

	//////////////////////ITERATORS FOR STL LIKE ALGORITHMS /////////////////////////////
	//__device__  __host__
    typedef T* iterator;
	//__device__  __host__
    typedef const T* const_iterator;
	
	__device__  __host__
	iterator begin() { return &dev_arr[0]; }
	__device__  __host__
    const_iterator begin() const { return &dev_arr[0]; }
	__device__  __host__
    iterator end() { return &dev_arr[array_size]; }
	__device__  __host__
    const_iterator end() const { return &dev_arr[array_size]; }

	////Beta Navigation along Dimensions//////////////
	__device__  __host__
	T nextX(smartSize step = 1)
	{		
		return adv4(step,0,0,0);
	}

	__device__  __host__
	T prevX(smartSize step = 1)
	{		
		return adv4(-step,0,0,0);
	}

	__device__  __host__
	T nextY(smartSize step = 1)
	{		
		return adv4(0,step,0,0);
	}

	__device__  __host__
	T prevY(smartSize step = 1)
	{		
		return adv4(0,-step,0,0);
	}

	__device__  __host__
	T nextZ(smartSize step = 1)
	{		
		return adv4(0,0,step,0);
	}

	__device__  __host__
	T prevZ(smartSize step = 1)
	{		
		return adv4(0,0,-step,0);
	}

	__device__  __host__
	T nextW(smartSize step = 1)
	{		
		return adv4(0,0,0,step);
	}

	__device__  __host__
	T prevW(smartSize step = 1)
	{		
		return adv4(0,0,0,-step);
	}

//////////////////////////////////////////////////////////////
	/////BETA CLASSES FOR DIMENSIONAL NAVIGATION////
//////////////////////////////////////////////////////////////
	//template<typename T> 
	//class dimNav
	//{
	//private: 
	//	int dimIdx; ////= 0; ////0,1,2,3,4 -> x,y,z,w
	//	
	//public:
	//	//__device__  __host__
	//	//dimNav()
	//	//{
	//	//	/*int _dimIdx = 0
	//	//	dimIdx = dimIdx;*/
	//	//}

	//	__device__  __host__
	//	dimNav(int _dimIdx = 0): dimIdx(_dimIdx)
	//	{
	//		//dimIdx = dimIdx;
	//	}

	//	__device__  __host__
	//	T &operator[](int _idx)
	//	{		
	//		switch (_idx)
	//		{
	//		case 0:////x navigation
	//			return adv4(_idx,0,0,0);
	//			break;
	//		case 1: /////y navigation
	//			return adv4(0,_idx,0,0);
	//			break;
	//		case 2://///z navigation
	//			return adv4(0,0,_idx,0);
	//			break;
	//		case 3://///w navigation
	//			return adv4(0,0,0,_idx);
	//			break;
	//			
	//		default://// default is x navigation
	//			return adv4(_idx,0,0,0);
	//			break;
	//		}		
	//		
	//	}

	//	__device__  __host__
	//	void setLocation (int locX = 0, int locY = 0, int locZ = 0, int locW = 0)
	//	{
	//		adv4(locX, locY, locZ, locW);
	//	}

	//	
	//	__device__  __host__
	//	T* begin() 
	//	{ 
	//		int _idx = 0;
	//		switch (_idx)
	//		{
	//		case 0:////x navigation
	//			return &seek4(_idx,iy,iz,iw);
	//			break;
	//		case 1: /////y navigation
	//			return &seek4(ix,_idx,iz,iw);
	//			break;
	//		case 2://///z navigation
	//			return &seek4(ix,iy,_idx,iw);
	//			break;
	//		case 3://///w navigation
	//			return &seek4(ix,iy,iz,_idx);
	//			break;
	//			
	//		default://// default is x navigation
	//			return &seek4(_idx,iy,iz,iw);
	//			break;
	//		}		
	//	}

	//	__device__  __host__
	//	const T* begin() const 
	//	{
	//		return const_cast<const T*>(begin());
	//		//int _idx = 0;
	//		//switch (_idx)
	//		//{
	//		//case 0:////x navigation

	//		//	return &seek4(_idx,iy,iz,iw);
	//		//	break;
	//		//case 1: /////y navigation
	//		//	return &seek4(ix,_idx,iz,iw);
	//		//	break;
	//		//case 2://///z navigation
	//		//	return &seek4(ix,iy,_idx,iw);
	//		//	break;
	//		//case 3://///w navigation
	//		//	return &seek4(ix,iy,iz,_idx);
	//		//	break;
	//		//	
	//		//default://// default is x navigation
	//		//	return &seek4(_idx,iy,iz,iw);
	//		//	break;
	//		//}		
	//	
	//	}

	//	__device__  __host__
	//	T* end() 
	//	{ 
	//		int _idx = getlen(dimIdx);
	//		switch (_idx)
	//		{
	//		case 0:////x navigation
	//			return &seek4(_idx,iy,iz,iw);
	//			break;
	//		case 1: /////y navigation
	//			return &seek4(ix,_idx,iz,iw);
	//			break;
	//		case 2://///z navigation
	//			return &seek4(ix,iy,_idx,iw);
	//			break;
	//		case 3://///w navigation
	//			return &seek4(ix,iy,iz,_idx);
	//			break;
	//			
	//		default://// default is x navigation
	//			return &seek4(_idx,iy,iz,iw);
	//			break;
	//		}		
	//			
	//	}


	//	__device__  __host__
	//	const T* end() const 
	//	{ 
	//		return const_cast<const T*>(end());
	//		//int _idx = getlen(dimIdx);
	//		//switch (_idx)
	//		//{
	//		//case 0:////x navigation
	//		//	return &seek4(_idx,iy,iz,iw);
	//		//	break;
	//		//case 1: /////y navigation
	//		//	return &seek4(ix,_idx,iz,iw);
	//		//	break;
	//		//case 2://///z navigation
	//		//	return &seek4(ix,iy,_idx,iw);
	//		//	break;
	//		//case 3://///w navigation
	//		//	return &seek4(ix,iy,iz,_idx);
	//		//	break;
	//		//	
	//		//default://// default is x navigation
	//		//	return &seek4(_idx,iy,iz,iw);
	//		//	break;
	//		//}		
	//	
	//	}


	//};

	//template<typename T> 
	//class viewNav
	//{
	//private: 
	//	int dimIdx; ////= 0; ////0,1,2,3,4 -> x,y,z,w
	//	
	//public:
	//	__device__  __host__
	//	viewNav(int _dimIdx = 0)
	//	{
	//		dimIdx = dimIdx;
	//	}

	//	__device__  __host__
	//	T &operator[](int _idx)
	//	{		
	//		switch (_idx)
	//		{
	//		case 0:////x navigation
	//			return vadv4(_idx,0,0,0);
	//			break;
	//		case 1: /////y navigation
	//			return vadv4(0,_idx,0,0);
	//			break;
	//		case 2://///z navigation
	//			return vadv4(0,0,_idx,0);
	//			break;
	//		case 3://///w navigation
	//			return vadv4(0,0,0,_idx);
	//			break;
	//			
	//		default://// default is x navigation
	//			return vadv4(_idx,0,0,0);
	//			break;
	//		}		
	//		
	//	}

	//	__device__  __host__
	//	void setLocation (int locX = 0, int locY = 0, int locZ = 0, int locW = 0)
	//	{
	//		vadv4(locX, locY, locZ, locW);
	//	}

	//	
	//	__device__  __host__
	//	T* begin() 
	//	{ 
	//		int _idx = 0;
	//		switch (_idx)
	//		{
	//		case 0:////x navigation
	//			return &vseek4(_idx,viy,viz,viw);
	//			break;
	//		case 1: /////y navigation
	//			return &vseek4(vix,_idx,viz,viw);
	//			break;
	//		case 2://///z navigation
	//			return &vseek4(vix,viy,_idx,viw);
	//			break;
	//		case 3://///w navigation
	//			return &vseek4(vix,viy,viz,_idx);
	//			break;
	//			
	//		default://// default is x navigation
	//			return &vseek4(_idx,viy,viz,viw);
	//			break;
	//		}		
	//	}

	//	__device__  __host__
	//	const T* begin() const 
	//	{
	//		return const_cast<const T*>(begin());
	//		
	//	}

	//	__device__  __host__
	//	T* end() 
	//	{ 
	//		int _idx = getViewLen(dimIdx);
	//		switch (_idx)
	//		{
	//		case 0:////x navigation
	//			return &vseek4(_idx,viy,viz,viw);
	//			break;
	//		case 1: /////y navigation
	//			return &vseek4(vix,_idx,viz,viw);
	//			break;
	//		case 2://///z navigation
	//			return &vseek4(vix,viy,_idx,viw);
	//			break;
	//		case 3://///w navigation
	//			return &vseek4(vix,viy,viz,_idx);
	//			break;
	//			
	//		default://// default is x navigation
	//			return &vseek4(_idx,viy,viz,viw);
	//			break;
	//		}		
	//			
	//	}


	//	__device__  __host__
	//	const T* end() const 
	//	{ 
	//		return const_cast<const T*>(end());	
	//	
	//	}


	//};

	//typedef dimNav<T> dimXarray;
	/////dimXarray(0); /// xarr;


};


/////END OF SMART ARRAY WRAPPER//////////////////////
//
//template<typename T, int mem_loc> 
//class smartNavigator
//{
//	//friend class smartArrayWrapper<T,mem_loc>;
//private: 
//	int dimIdx; ////= 0; ////0,1,2,3,4 -> x,y,z,w
//	smartArrayWrapper<T,mem_loc> arr;
//
//public:
//	//__device__  __host__
//	//dimNav()
//	//{
//	//	/*int _dimIdx = 0
//	//	dimIdx = dimIdx;*/
//	//}
//
//	__device__  __host__
//	smartNavigator(smartArrayWrapper<T,mem_loc> &_arr, int _dimIdx = 0)////: dimIdx(_dimIdx)
//	{
//		dimIdx = dimIdx;
//		arr = &_arr;
//	}
//
//
//	__device__  __host__
//	T &operator[](int _idx)
//	{		
//		switch (dimIdx)
//		{
//		case 0:////x navigation
//			return arr.adv4(_idx,0,0,0);
//			break;
//		case 1: /////y navigation
//			return arr.adv4(0,_idx,0,0);
//			break;
//		case 2://///z navigation
//			return arr.adv4(0,0,_idx,0);
//			break;
//		case 3://///w navigation
//			return arr.adv4(0,0,0,_idx);
//			break;
//				
//		default://// default is x navigation
//			return arr.adv4(_idx,0,0,0);
//			break;
//		}		
//			
//	}
//
//	__device__  __host__
//	void setLocation (int locX = 0, int locY = 0, int locZ = 0, int locW = 0)
//	{
//		arr.adv4(locX, locY, locZ, locW);
//	}
//
//
//	__device__  __host__
//	void setIndex (int _dimIdx = 0)
//	{
//		dimIdx = _dimIdx;
//	}
//
//		
//	__device__  __host__
//	T* begin(int _dimIdx = 0) 
//	{ 
//		int _idx = 0;
//
//		dimIdx = _dimIdx;
//
//		int ix = arr.ix, iy = arr.iy, iz = arr.iz, iw = arr.iw;
//
//		switch (_dimIdx)
//		{
//		case 0:////x navigation
//			return  arr.seek4_ref(_idx,iy,iz,iw);
//			break;
//		case 1: /////y navigation
//			return  arr.seek4_ref(ix,_idx,iz,iw);
//			break;
//		case 2://///z navigation
//			return  arr.seek4_ref(ix,iy,_idx,iw);
//			break;
//		case 3://///w navigation
//			return  arr.seek4_ref(ix,iy,iz,_idx);
//			break;
//				
//		default://// default is x navigation
//			return  arr.seek4_ref(_idx,iy,iz,iw);
//			break;
//		}		
//	}
//
//	__device__  __host__
//	const T* begin(int _dimIdx = 0) const 
//	{
//		return const_cast<const T*>(begin(_dimIdx));
//		
//	}
//
//	__device__  __host__
//	T* end(int _dimIdx = 0) 
//	{ 
//		dimIdx = _dimIdx;
//		int _idx = arr.getlen(dimIdx);
//		int ix = arr.ix, iy = arr.iy, iz = arr.iz, iw = arr.iw;
//
//		switch (_dimIdx)
//		{
//		case 0:////x navigation
//			return  arr.seek4_ref(_idx,iy,iz,iw);
//			break;
//		case 1: /////y navigation
//			return  arr.seek4_ref(ix,_idx,iz,iw);
//			break;
//		case 2://///z navigation
//			return  arr.seek4_ref(ix,iy,_idx,iw);
//			break;
//		case 3://///w navigation
//			return  arr.seek4_ref(ix,iy,iz,_idx);
//			break;
//				
//		default://// default is x navigation
//			return  arr.seek4_ref(_idx,iy,iz,iw);
//			break;
//		}		
//				
//	}
//
//
//	__device__  __host__
//	const T* end(int _dimIdx = 0) const 
//	{ 
//		return const_cast<const T*>(end(_dimIdx));
//		
//	}
//	
//};
//
//template<typename T, int mem_loc> 
//class smartViewNavigator
//{
//private: 
//	int dimIdx; ////= 0; ////0,1,2,3,4 -> x,y,z,w
//	smartArrayWrapper<T,mem_loc> arr;
//
//public:
//	//__device__  __host__
//	//dimNav()
//	//{
//	//	/*int _dimIdx = 0
//	//	dimIdx = dimIdx;*/
//	//}
//
//	__device__  __host__
//	smartViewNavigator(smartArrayWrapper<T,mem_loc> _arr, int _dimIdx = 0)////: dimIdx(_dimIdx)
//	{
//		dimIdx = dimIdx;
//		arr = _arr;
//	}
//
//
//	__device__  __host__
//	T &operator[](int _idx)
//	{		
//		switch (dimIdx)
//		{
//		case 0:////x navigation
//			return arr.vadv4(_idx,0,0,0);
//			break;
//		case 1: /////y navigation
//			return arr.vadv4(0,_idx,0,0);
//			break;
//		case 2://///z navigation
//			return arr.vadv4(0,0,_idx,0);
//			break;
//		case 3://///w navigation
//			return arr.vadv4(0,0,0,_idx);
//			break;
//				
//		default://// default is x navigation
//			return arr.vadv4(_idx,0,0,0);
//			break;
//		}		
//			
//	}
//
//	__device__  __host__
//	void setLocation (int locX = 0, int locY = 0, int locZ = 0, int locW = 0)
//	{
//		arr.vadv4(locX, locY, locZ, locW);
//	}
//
//
//	__device__  __host__
//	void setIndex (int _dimIdx = 0)
//	{
//		dimIdx = _dimIdx;
//	}
//
//		
//	__device__  __host__
//	T* begin(int _dimIdx = 0) 
//	{ 
//		int _idx = 0;
//
//		dimIdx = _dimIdx;
//
//		switch (_dimIdx)
//		{
//		case 0:////x navigation
//			return &arr.vseek4(_idx,iy,iz,iw);
//			break;
//		case 1: /////y navigation
//			return &arr.vseek4(ix,_idx,iz,iw);
//			break;
//		case 2://///z navigation
//			return &arr.vseek4(ix,iy,_idx,iw);
//			break;
//		case 3://///w navigation
//			return &arr.vseek4(ix,iy,iz,_idx);
//			break;
//				
//		default://// default is x navigation
//			return &arr.vseek4(_idx,iy,iz,iw);
//			break;
//		}		
//	}
//
//	__device__  __host__
//	const T* begin(int _dimIdx = 0) const 
//	{
//		return const_cast<const T*>(begin(_dimIdx));
//		
//	}
//
//	__device__  __host__
//	T* end(int _dimIdx = 0) 
//	{ 
//		dimIdx = _dimIdx;
//		int _idx = arr.getViewLen(dimIdx);
//
//		switch (_dimIdx)
//		{
//		case 0:////x navigation
//			return &arr.vseek4(_idx,iy,iz,iw);
//			break;
//		case 1: /////y navigation
//			return &arr.vseek4(ix,_idx,iz,iw);
//			break;
//		case 2://///z navigation
//			return &arr.vseek4(ix,iy,_idx,iw);
//			break;
//		case 3://///w navigation
//			return &arr.vseek4(ix,iy,iz,_idx);
//			break;
//				
//		default://// default is x navigation
//			return &arr.vseek4(_idx,iy,iz,iw);
//			break;
//		}		
//				
//	}
//
//
//	__device__  __host__
//	const T* end(int _dimIdx = 0) const 
//	{ 
//		return const_cast<const T*>(end(_dimIdx));
//		
//	}
//	
//};
//


////free the data behind a wrapper. the wrapper is reset, so its destructor will not free it again.
template <typename T, int mem_loc> 
	inline __device__  __host__ cudaError_t smartFree(smartArrayWrapper<T,mem_loc> &other)
	{
		return other.destroy();
	}

////miscellanous wrappers
class smartDeviceManager
{
	////beta////
private:

	int device_id; //// device id
	bool reset_on_exit; ///used to check if automatic reset of device is called
	bool _is_mapped_device; ///// check if a device has been wrapped

	cudaError_t _setHeapLimit(size_t bytes)
	{
		int previous = 0;
		cudaGetDevice(&previous);

		cudaError_t cudaStatus = cudaSetDevice(device_id);
		if (cudaStatus == cudaSuccess) {cudaStatus = cudaDeviceSetLimit(cudaLimitMallocHeapSize, bytes);}
		cudaSetDevice(previous);

		if (cudaStatus != cudaSuccess) {
			printf("cudaDeviceSetLimit returned error code %d!\n", cudaStatus);
		}
		return cudaStatus;
	}

public:

	smartDeviceManager()
	{
		device_id = -1;
		reset_on_exit = false;
		_is_mapped_device = false;
	}

	smartDeviceManager(int dev_id)
	{
		device_id = dev_id;
		reset_on_exit = false;
		_is_mapped_device = true;
	}

	smartDeviceManager(int dev_id, bool _reset_on_exit)
	{
		device_id = dev_id;
		reset_on_exit = _reset_on_exit;
		_is_mapped_device = true;
	}

	~smartDeviceManager()
	{
		if(reset_on_exit)
		{
			//initializeDevice();
			if (_is_mapped_device)
			{
				resetDevice();
			}
		}
	}

	cudaError_t chooseDevice(cudaDeviceProp deviceProp)
	{
		int device;
		cudaError_t cudaStatus = cudaSuccess;
		cudaStatus = cudaChooseDevice(&device, &deviceProp);
		if (cudaStatus != cudaSuccess) {
			printf("Choose Device failed!  Do you have a CUDA-capable GPU installed?");        
		}
		device_id = device;
		return cudaStatus;
	}

#define deviceDefault 0
#define deviceMaxMemory 1
#define deviceMaxSharedMemory 2
#define deviceMaxClock 3
#define deviceMaxCC 4
#define deviceMaxSMX 5
#define deviceMaxSMXThreads 6
#define deviceMaxBlockThreads 7
#define deviceHasGraphics 8
#define deviceNoGraphics 9
#define deviceUnused 10
//#define deviceManual 7


	////some cudaDeviceProp fields were removed in CUDA 13. attributes work with every version.
	static int getDeviceAttribute(cudaDeviceAttr attribute, int dev_id)
	{
		int value = 0;
		cudaDeviceGetAttribute(&value, attribute, dev_id);
		return value;
	}

	cudaError_t autoSelectDevice(int selectFlag = 0)
	{
		cudaError_t cudaStatus = cudaSuccess;
		cudaDeviceProp devProp;

		int devCnt;
		cudaStatus = cudaGetDeviceCount(&devCnt);
		if (cudaStatus != cudaSuccess) {
			printf("Choose Device failed!  Do you have a CUDA-capable GPU installed?");  
			return cudaStatus;
		}

		int bestDeviceID = 0;
		////for (int i = 0; i < devCnt; i++)
		{			
			switch (selectFlag )
			{
			case deviceDefault:
				/*for (int i = 0; i < devCnt; i++)
				{

				}
				break; */
				bestDeviceID = 0;
				break; 
			case deviceMaxMemory:
				{
					size_t maxMem = 0;
					for (int i = 0; i < devCnt; i++)
					{
						cudaGetDeviceProperties(&devProp,i);
						size_t m = devProp.totalGlobalMem;
						if (m > maxMem) {maxMem = m; bestDeviceID = i;}
					}
					
				}
				break; 
			case deviceMaxSharedMemory:
				{
					int maxSMem = 0;
					for (int i = 0; i < devCnt; i++)
					{
						cudaGetDeviceProperties(&devProp,i);
						int m = devProp.sharedMemPerBlock;
						if (m > maxSMem) {maxSMem = m; bestDeviceID = i;}
					}
					
				}
				break; 
			case deviceMaxClock:
				{
					int maxClock = 0;
					for (int i = 0; i < devCnt; i++)
					{
						cudaGetDeviceProperties(&devProp,i);
						int m = getDeviceAttribute(cudaDevAttrClockRate, i);
						if (m > maxClock) {maxClock = m; bestDeviceID = i;}
					}
					 
				}
				break;
			case deviceMaxCC:
				{
					int maxCmajor = 1, maxCminor = 0;
					for (int i = 0; i < devCnt; i++)
					{
						cudaGetDeviceProperties(&devProp,i);
						int m = devProp.major;
						int n = devProp.minor;
						if (m == maxCmajor)
						{
							if (n  >= maxCminor)
							{
								maxCmajor = m; 
								maxCminor = n; 
								bestDeviceID = i;
							}
						}
						else if (m > maxCmajor)
						{
							maxCminor = 0;
							if (n  >= maxCminor)
							{
								maxCmajor = m; 
								maxCminor = n; 
								bestDeviceID = i;
							}
						}
					}
					 
				}
				break;
			case deviceMaxSMX:
				{
					int maxSMX = 1;
					for (int i = 0; i < devCnt; i++)
					{
						cudaGetDeviceProperties(&devProp,i);
						int m = devProp.multiProcessorCount;
						if (m > maxSMX) {maxSMX = m; bestDeviceID = i;}
					}
					 
				}
				break;
			case deviceMaxBlockThreads:
				{
					int maxBlockThreads = 1;
					for (int i = 0; i < devCnt; i++)
					{
						cudaGetDeviceProperties(&devProp,i);
						int m = devProp.maxThreadsPerBlock;
						if (m > maxBlockThreads) {maxBlockThreads = m; bestDeviceID = i;}
					}
				
				}
				break; 
			case deviceMaxSMXThreads:
				{
					int maxSMXThreads = 1;
					for (int i = 0; i < devCnt; i++)
					{
						cudaGetDeviceProperties(&devProp,i);
						int m = devProp.maxThreadsPerMultiProcessor;
						if (m > maxSMXThreads) {maxSMXThreads = m; bestDeviceID = i;}
					}
					 
				}
				break;
			case deviceHasGraphics:
				{
					int maxCmajor = 1, maxCminor = 0;
					for (int i = 0; i < devCnt; i++)
					{
						cudaGetDeviceProperties(&devProp,i);
						int m = devProp.major;
						int n = devProp.minor;
						if(getDeviceAttribute(cudaDevAttrKernelExecTimeout, i))
						{
							if (m == maxCmajor)
							{
								if (n  >= maxCminor)
								{
									maxCmajor = m; 
									maxCminor = n; 
									bestDeviceID = i;
								}
							}
							else if (m > maxCmajor)
							{
								maxCminor = 0;
								if (n  >= maxCminor)
								{
									maxCmajor = m; 
									maxCminor = n; 
									bestDeviceID = i;
								}
							}
						}
					}
					
				}
				break; 
			case deviceNoGraphics:
				{
					int maxCmajor = 1, maxCminor = 0;
					for (int i = 0; i < devCnt; i++)
					{
						cudaGetDeviceProperties(&devProp,i);
						int m = devProp.major;
						int n = devProp.minor;
						if(!getDeviceAttribute(cudaDevAttrKernelExecTimeout, i))
						{
							if (m == maxCmajor)
							{
								if (n  >= maxCminor)
								{
									maxCmajor = m; 
									maxCminor = n; 
									bestDeviceID = i;
								}
							}
							else if (m > maxCmajor)
							{
								maxCminor = 0;
								if (n  >= maxCminor)
								{
									maxCmajor = m; 
									maxCminor = n; 
									bestDeviceID = i;
								}
							}
						}
					}
					
				}
				break; 
			/*
			case deviceUnused:
				for (int i = 0; i < devCnt; i++)
				{
				}
				break; */

			default:
				bestDeviceID = 0;
				break;
			}
		}
				
		cudaStatus = initializeDevice(bestDeviceID);		
		return cudaStatus;
	}

	void mapDevice(int dev_id = 0)
	{
		device_id = dev_id;
		_is_mapped_device = true;
	}

	void removeDeviceMap()
	{
		device_id = -1;
		_is_mapped_device = false;
	}

	////makes this the current device. new wrappers record it as their device.
	cudaError_t setDevice()
	{
		cudaError_t cudaStatus = cudaSetDevice(device_id);
		if (cudaStatus != cudaSuccess) {
			printf("Set Device failed!  Do you have a CUDA-capable GPU installed?\n");        
			return cudaStatus;
		}
		__device_id = device_id;
		return cudaStatus;
	}

	cudaError_t initializeDevice(int dev_id=0)
	{
		device_id = dev_id;
		cudaError_t cudaStatus = setDevice();
		if (cudaStatus == cudaSuccess) {_is_mapped_device = true;}
		return cudaStatus;
	}

	////the methods below act on this device, then restore the device that was current before
	cudaError_t resetDevice(bool clean_global_state = false)
	{
		int previous = 0;
		cudaGetDevice(&previous);

		cudaError_t cudaStatus = cudaSetDevice(device_id);
		if (cudaStatus == cudaSuccess) {cudaStatus = cudaDeviceReset();}
		cudaSetDevice(previous);

		if (cudaStatus != cudaSuccess) {
			printf("Device Reset failed!\n");	
			return cudaStatus;
		}

		__clean_globals = clean_global_state;
		return cudaStatus;
	}

	cudaError_t  synchronize()
	{
		int previous = 0;
		cudaGetDevice(&previous);

		cudaError_t cudaStatus = cudaSetDevice(device_id);
		if (cudaStatus == cudaSuccess) {cudaStatus = cudaDeviceSynchronize();}
		cudaSetDevice(previous);

		if (cudaStatus != cudaSuccess) {
			printf("cudaDeviceSynchronize returned error code %d after launching Kernel!\n", cudaStatus);
		}
		return cudaStatus;
	}

	////set malloc heap limit - in bytes
	cudaError_t  setDeviceLimit(int memory_size)
	{
		return _setHeapLimit((size_t)memory_size);
	}

	////set malloc heap limit - in KB
	cudaError_t  setDeviceLimitKB(int memory_size)
	{
		return _setHeapLimit((size_t)memory_size * 1024);
	}

	////set malloc heap limit - in MB
	cudaError_t  setDeviceLimitMB(int memory_size)
	{
		return _setHeapLimit((size_t)memory_size * 1024 * 1024);
	}

	int  getDeviceID()
	{
		return device_id;
	}

	cudaDeviceProp  getDeviceProperties()
	{
		cudaError_t cudaStatus = cudaSuccess;
		cudaDeviceProp deviceProp;
		cudaGetDeviceProperties(&deviceProp, device_id);

		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Device selection and properties failed!\n");			
		}

		return deviceProp;
	}

	cudaDeviceProp  printDeviceInfo()
	{
		cudaError_t cudaStatus = cudaSuccess;
		cudaDeviceProp deviceProp;
		cudaGetDeviceProperties(&deviceProp, device_id);
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Device selection and properties failed!\n");			
		}

		printf("Name: \t%s \nID: \t%d \nCC: \t%d.%d\n",
				deviceProp.name, device_id, deviceProp.major, deviceProp.minor);
		

		return deviceProp;
	}

	////name used up to the released v0.2.0
	cudaDeviceProp  printDeviceProperties() { return printDeviceInfo(); }

	cudaDeviceProp  printDeviceInfoFull()
	{
		cudaError_t cudaStatus = cudaSuccess;
		cudaDeviceProp deviceProp;
		cudaGetDeviceProperties(&deviceProp, device_id);
		cudaStatus = cudaGetLastError();
		if (cudaStatus != cudaSuccess) {
			printf("Device selection and properties failed!\n");			
		}

		{
			printf("Major revision number:         %d\n",  deviceProp.major);
			printf("Minor revision number:         %d\n",  deviceProp.minor);
			printf("Name:                          %s\n",  deviceProp.name);
			printf("Total global memory:           %zu\n",  deviceProp.totalGlobalMem);
			printf("Total shared memory per block: %zu\n",  deviceProp.sharedMemPerBlock);
			printf("Total registers per block:     %d\n",  deviceProp.regsPerBlock);
			printf("Warp size:                     %d\n",  deviceProp.warpSize);
			printf("Maximum memory pitch:          %zu\n",  deviceProp.memPitch);
			printf("Maximum threads per block:     %d\n",  deviceProp.maxThreadsPerBlock);
			for (int i = 0; i < 3; ++i)
			printf("Maximum dimension %d of block:  %d\n", i, deviceProp.maxThreadsDim[i]);
			for (int i = 0; i < 3; ++i)
			printf("Maximum dimension %d of grid:   %d\n", i, deviceProp.maxGridSize[i]);
			printf("Clock rate:                    %d\n",  getDeviceAttribute(cudaDevAttrClockRate, device_id));
			printf("Total constant memory:         %zu\n",  deviceProp.totalConstMem);
			printf("Texture alignment:             %zu\n",  deviceProp.textureAlignment);
			printf("Concurrent copy and execution: %s\n",  (getDeviceAttribute(cudaDevAttrGpuOverlap, device_id) ? "Yes" : "No"));
			printf("Number of multiprocessors:     %d\n",  deviceProp.multiProcessorCount);
			printf("Kernel execution timeout:      %s\n",  (getDeviceAttribute(cudaDevAttrKernelExecTimeout, device_id) ? "Yes" : "No"));
		}
		
		return deviceProp;
	}
};

class smartEvent
{
private: 
	cudaEvent_t start, stop;
	bool _stoped;

public:

	smartEvent()
	{
		cudaEventCreate(&start);
		cudaEventCreate(&stop);
		initialize();
	}

	~smartEvent()
	{
		cudaEventDestroy(start);
		cudaEventDestroy(stop);
	}

	void initialize()
	{
		cudaEventRecord(start, 0);
		cudaEventRecord(stop, 0);
		_stoped = false;
	}

	inline
	void recStart()
	{
		initialize();
		cudaEventRecord(start, 0);
	}	

	inline
	void recStop()
	{
		cudaEventRecord(stop, 0);
		_stoped = true;
	}


	float elapsedTime()
	{
		float elapsedTime = 0;
		if(_stoped)
		{
			cudaEventSynchronize(stop);
			cudaEventElapsedTime(&elapsedTime, start, stop);
		}
		return elapsedTime;
	}

	float printElapsedTime()
	{
		float ms = elapsedTime(); ////waits for the stop event
		printf("Elapsed time is %fms\n",ms);
		return ms;
	}
};


/////BETA testing of code: Smart Config //////////////////////
class smartConfig
{
////beta testing/////
private:
	int device_id;
	smartSize problem_size;
	cudaDeviceProp deviceProp;
	int configRank; //// rank of the config //// 1, 2, 3 for 1,2,3 dimensions. like x,y,z dimensions

	///return params 
	int threads_per_block;
	int num_blocks;


	void _initialize(smartSize data_size, int dev_id, int threads, int blocks)
	{
		device_id = dev_id;
		problem_size = data_size;
		cudaGetDeviceProperties(&deviceProp, device_id);
		threads_per_block = threads;
		num_blocks = blocks;
	}

	void _calcConfig(int dim_size)
	{
		smartSize launch_thread_size = problem_size + problem_size % 32;
		smartSize launch_block_size = (launch_thread_size / deviceProp.maxThreadsPerBlock) + ((launch_thread_size%deviceProp.maxThreadsPerBlock)?1:0);
		num_blocks = (launch_block_size % 128) + launch_block_size;
		int maxBlockDimX = deviceProp.maxThreadsDim[0];
		if (num_blocks > maxBlockDimX ) num_blocks = maxBlockDimX;
	}

public:

	smartConfig()
	{
		_initialize(0,0,-1,-1);		
	}

	smartConfig(smartSize data_size)
	{
		_initialize(data_size,0,-1,-1);
	}

	smartConfig(smartSize data_size, int dev_id)
	{
		_initialize(data_size,dev_id,-1,-1);
	}
	
	smartConfig(smartSize data_size, int dev_id, int threads, int blocks)
	{
		_initialize(data_size,dev_id, threads, blocks);
	}

	~smartConfig()
	{

	}

	void setDataSize(smartSize data_size)
	{
		problem_size = data_size;
	}

	void config(int threads, int blocks)
	{
		threads_per_block = threads;
		num_blocks = blocks;
	}

	void setDeviceId(int dev_id)
	{
		device_id = dev_id;
	}

	smartSize getDataSize()
	{
		return problem_size;
	}

	int getDeviceId()
	{
		return device_id;
	}

	int getBlockSize()
	{
		if (num_blocks <= 0)
		{
			_calcConfig(problem_size);
		}
		return num_blocks;
	}

	int getThreadSize()
	{
		if (threads_per_block <=0)
		{
			return deviceProp.maxThreadsPerBlock;
		}
		return threads_per_block;
	}

};


///// end BETA testing of code //////////////////////

//////////////////////KERNEL THREAD, BLOCK AND GRID INDEX AND SIZE SUB FUNCTIONS //////////////////////
#define __KERNEL__ __global__
//
//Notes: all num and size have default value of -1 to calculate the total number/size across all dimensions,
//		   use 0,1,2 to find the number or size for a specific dimension (x,y,z). 
//		   index and offset have default value of 0, and return the default for the X dimension
//

////local index in 1D
__device__ inline int __local_index(int dim = 0)
{
	int tid = 0;
	switch(dim)
	{
	case 0:
		tid = threadIdx.x;
		break;
	case 1:
		tid = threadIdx.y;
		break;
	case 2:
		tid = threadIdx.z;
		break;
	default:
		tid = threadIdx.x;
	}
	
	return tid;
}

////global index along one dimension
__device__ inline int __global_index(int dim = 0)
{
	int tid = 0;
	switch(dim)
	{
	case 0:
		tid =  blockIdx.x * blockDim.x + threadIdx.x;
		break;
	case 1:
		tid =  blockIdx.y * blockDim.y + threadIdx.y;
		break;
	case 2:
		tid =  blockIdx.z * blockDim.z + threadIdx.z;
		break;
	default:
		tid =  blockIdx.x * blockDim.x + threadIdx.x;
	}
	
	return tid;
}

////number of blocks
__device__ inline int __num_blocks(int dim = -1 )
{
	int tid = 0;
	switch(dim)
	{
	case 0:
		tid =  gridDim.x;
		break;
	case 1:
		tid =  gridDim.y;
		break;
	case 2:
		tid =  gridDim.z;
		break;
	default:
		tid =  gridDim.x * gridDim.y * gridDim.z;
	}
	
	return tid;
}

/////alias for num_blocks
__device__ inline int __num_groups(int dim = -1)
{		
	return __num_blocks(dim);
}


__device__ inline int __block_index(int dim = 0)
{
	int tid = 0;
	switch(dim)
	{
	case 0:
		tid =  blockIdx.x;
		break;
	case 1:
		tid =  blockIdx.y;
		break;
	case 2:
		tid =  blockIdx.z;
		break;
	default:
		tid =  blockIdx.x;
	}
	
	return tid;
}

/////alias for block_index
__device__ inline int __group_index(int dim = 0)
{		
	return __block_index(dim);
}

////number of threads in a block
__device__ inline int __block_size(int dim = -1)
{
	int tid = 0;
	switch(dim)
	{
	case 0:
		tid =  blockDim.x;
		break;
	case 1:
		tid =  blockDim.y;
		break;
	case 2:
		tid =  blockDim.z;
		break;
	/*case 3:
		tid =  blockDim.x * blockDim.y * blockDim.z ;
		break;*/
	default:
		//tid =  blockDim.x;
		tid =  blockDim.x * blockDim.y * blockDim.z ;
	}
	
	return tid;
}

/////alias for __block_size
__device__ inline int __group_size(int dim = -1)
{		
	return __block_size(dim);
}

/////alias for __block_size
__device__ inline int __local_size(int dim = -1)
{		
	return __block_size(dim);
}

////total number of threads in a grid
__device__ inline int __launch_size(int dim = -1)
{
	int tid = 0;
	switch(dim)
	{
	case 0:
		tid =  gridDim.x * blockDim.x;
		break;
	case 1:
		tid =  gridDim.y * blockDim.y;
		break;
	case 2:
		tid =  gridDim.z * blockDim.z;
		break;
	default:
		tid =  (gridDim.x * blockDim.x) * (gridDim.y * blockDim.y) * (gridDim.z * blockDim.z);
	}
	
	return tid;
}

/////alias for __launch_size
__device__ inline int __global_size(int dim = -1)
{		
	return __launch_size(dim);
}

/////alias for __launch_size
__device__ inline int __stride(int dim = 0)
{		
	return __launch_size(dim);
}


///// BETA --linear element position in 3D  grid and block launches (for reference linear access is x) ///////

////unique  block global index along one dimension in a 3D space
__device__ inline int __unique_block_index(int dim = 0)
{
	int tid = 0;
	switch(dim)
	{
	case 0:
		tid = blockIdx.x + blockIdx.y * gridDim.x + gridDim.x * gridDim.y * blockIdx.z; 
		break;
	case 1:
		tid = blockIdx.y + blockIdx.z * gridDim.y + gridDim.y * gridDim.z * blockIdx.x; 
		break;
	case 2:
		tid = blockIdx.z + blockIdx.x * gridDim.z + gridDim.z * gridDim.x * blockIdx.y; 
		break;
	default:
		tid = blockIdx.x + blockIdx.y * gridDim.x + gridDim.x * gridDim.y * blockIdx.z; 
	}
	
	return tid;
}

/////alias for unique block_index
__device__ inline int __unique_group_index(int dim = 0)
{		
	return __unique_block_index(dim);
}


////local offset for indexing in 3D space
__device__ inline int __unique_local_offset(int dim = 0)
{
	int tid = 0;
	switch(dim)
	{
	case 0:
		tid = (threadIdx.y * (blockDim.x)) + (threadIdx.z * (blockDim.x * blockDim.y));
		break;
	case 1:
		tid = (threadIdx.z * (blockDim.y)) + (threadIdx.x * (blockDim.y * blockDim.z)); 
		break;
	case 2:
		tid = (threadIdx.x * (blockDim.z)) + (threadIdx.y * (blockDim.z * blockDim.x)); 
		break;
	default:
		tid = (threadIdx.y * (blockDim.x)) + (threadIdx.z * (blockDim.x * blockDim.y));
	}
	
	return tid;
}



////global block offset to get to the local block along one dimension
__device__ inline int __global_unique_index(int dim = 0)
{
	int tid = 0;
	switch(dim)
	{
	case 0:
		tid = __unique_block_index(dim) * __block_size() //// (blockDim.x * blockDim.y * blockDim.z)   
			+ __unique_local_offset(dim) ////(threadIdx.y * (blockDim.x)) + (threadIdx.z * (blockDim.x * blockDim.y)) 
			+ __local_index(dim); ////(threadIdx.x);
		break;
	case 1:
		tid = __unique_block_index(dim) * __block_size() //// (blockDim.x * blockDim.y * blockDim.z)   
			+ __unique_local_offset(dim) ////(threadIdx.z * (blockDim.y)) + (threadIdx.x * (blockDim.y * blockDim.z)) 
			+ __local_index(dim); ////(threadIdx.y);
		break;
	case 2:
		tid = __unique_block_index(dim) * __block_size() //// (blockDim.x * blockDim.y * blockDim.z)   
			+ __unique_local_offset(dim) ////(threadIdx.x * (blockDim.z)) + (threadIdx.y * (blockDim.z * blockDim.x)) 
			+ __local_index(dim); ////(threadIdx.z);
		break;
	default:
		tid = __unique_block_index(dim) * __block_size() //// (blockDim.x * blockDim.y * blockDim.z)   
			+ __unique_local_offset(dim) ////(threadIdx.y * (blockDim.x)) + (threadIdx.z * (blockDim.x * blockDim.y)) 
			+ __local_index(dim); ////(threadIdx.x);
	}
	
	return tid;
}


/////alias for unique block_index
__device__ inline int __global_index_unique(int dim = 0)
{		
	return __global_unique_index(dim);
}

