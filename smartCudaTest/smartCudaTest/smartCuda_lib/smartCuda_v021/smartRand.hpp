/*
 *  SMART CUDA 0.2.1 (27th Dec, 2026)
 *
 *
 *  Copyright 2014 by Mark Amo-Boateng (smartcuda@outlook.com)
 *
 *  For tutorials and more information, go to:
 *  http://markamo.github.io/Smart-Cuda/
 *
 *
 */


#pragma once 

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <cuda.h>
#include <curand.h>
#include <curand_kernel.h>

#include "../smartCuda_021.h"


////the launchers below use 64 x 64 threads, and each thread needs its own state.
////arrays can be larger than the number of states.
#define SMART_RAND_THREADS (64 * 64)

static __device__ curandState *defaultStates;
static __device__ curandStateMRG32k3a *defaultMRG32kstate;

static bool _default_rand_initialized = false;
static bool _default_rand_MRG32k_initialized = false;
static int rand_size = 0;
static int rand_size_MRG32k = 0;

////State is curandState or curandStateMRG32k3a
template <typename State>
__global__ void setup_rand_kernel(State *state, unsigned int size, unsigned int seed)
{
	unsigned int id = threadIdx.x + blockIdx.x * blockDim.x;
	
	/* Each thread gets same seed, a different sequence 
	number, no offset */
	while (id < size)
	{
		curand_init(seed, id, 0, &state[id]);
		id += blockDim.x * gridDim.x;
	}
}

template <typename T, typename State>
__global__ void generate_uniform_kernel(T* result, smartSize size, State *state )
{
	smartSize id = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	if (id >= size) return; ////nothing to do for this thread
	
	/* Copy state to local memory for efficiency */
	smartSize state_id = id;
	State localState = state[state_id];

	/* Generate pseudo-random uniforms */
	while (id < size)
	{
		result[id] = (T) (curand_uniform(&localState));	
		id += blockDim.x * gridDim.x;
	}

	/* Copy state back to global memory, so the next call continues the sequence */
	state[state_id] = localState;	
}

template <typename T, typename State>
__global__ void generate_uniform_range_kernel(T* result, T lower, T upper, smartSize size, State *state )
{
	smartSize id = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	if (id >= size) return; ////nothing to do for this thread
	
	/* Copy state to local memory for efficiency */
	smartSize state_id = id;
	State localState = state[state_id];

	/* Generate pseudo-random uniforms */
	while (id < size)
	{
		result[id] = (T) (lower + (curand_uniform(&localState) * (upper - lower)));	
		id += blockDim.x * gridDim.x;
	}

	/* Copy state back to global memory, so the next call continues the sequence */
	state[state_id] = localState;	
}


template <typename T, typename State>
__device__ 
inline T unif_grand(State *state,  int id)
{
	return (T) curand_uniform(&state[id]);
}


template <typename T, typename State>
__device__ 
inline T unif_grand(State &state)
{
	return (T) curand_uniform(&state);
}


////MRG32k3a versions of the launchers. pass defaultMRG32kstate or your own states.
template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize size, curandStateMRG32k3a *state)
{
	generate_uniform_kernel<<<64, 64>>>(dev_Array, size, state);
	return cudaGetLastError();
}

template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize size, curandStateMRG32k3a *state)
{
	generate_uniform_range_kernel<<<64, 64>>>(dev_Array, min, max, size, state);
	return cudaGetLastError();
}


template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize size, curandState *state = defaultStates)
{
	cudaError_t cudaStatus = cudaSuccess;
    generate_uniform_kernel<<<64, 64>>>(dev_Array, size, state);
	////check for launch errors
	cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
		//////goto Error;
	}
	return cudaStatus;
}


template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize sizeX, const smartSize sizeY, curandState *state = defaultStates)
{
	smartSize size = sizeX * sizeY;
	cudaError_t cudaStatus = cudaSuccess;
    generate_uniform_kernel<<<64, 64>>>(dev_Array, size, state);
	////check for launch errors
	cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
		//////goto Error;
	}
	return cudaStatus;
}


template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize sizeX, const smartSize sizeY, const smartSize sizeZ, curandState *state = defaultStates)
{
	smartSize size = sizeX * sizeY * sizeZ;
	cudaError_t cudaStatus = cudaSuccess;
    generate_uniform_kernel<<<64, 64>>>(dev_Array, size, state);
	////check for launch errors
	cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
		//////goto Error;
	}
	return cudaStatus;
}


template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize sizeX, const smartSize sizeY, const smartSize sizeZ, const smartSize sizeW, curandState *state = defaultStates)
{
	smartSize size = sizeX * sizeY * sizeZ * sizeW;
	cudaError_t cudaStatus = cudaSuccess;
    generate_uniform_kernel<<<64, 64>>>(dev_Array, size, state);
	////check for launch errors
	cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
		//////goto Error;
	}
	return cudaStatus;
}



template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize size, curandState *state = defaultStates)
{
	cudaError_t cudaStatus = cudaSuccess;
    generate_uniform_range_kernel<<<64, 64>>>(dev_Array, min, max, size, state);
	////check for launch errors
	cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
		//////goto Error;
	}
	return cudaStatus;
}


template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize sizeX, const smartSize sizeY, curandState *state = defaultStates)
{
	smartSize size = sizeX * sizeY;
	cudaError_t cudaStatus = cudaSuccess;
    generate_uniform_range_kernel<<<64, 64>>>(dev_Array, min, max, size, state);
	////check for launch errors
	cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
		//////goto Error;
	}
	return cudaStatus;
}


template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize sizeX, const smartSize sizeY, const smartSize sizeZ, curandState *state = defaultStates)
{
	smartSize size = sizeX * sizeY * sizeZ;
	cudaError_t cudaStatus = cudaSuccess;
    generate_uniform_range_kernel<<<64, 64>>>(dev_Array, min, max, size, state);
	////check for launch errors
	cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
		//////goto Error;
	}
	return cudaStatus;
}


template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize sizeX, const smartSize sizeY, const smartSize sizeZ, const smartSize sizeW, curandState *state = defaultStates)
{
	smartSize size = sizeX * sizeY * sizeZ * sizeW;
	cudaError_t cudaStatus = cudaSuccess;
    generate_uniform_range_kernel<<<64, 64>>>(dev_Array, min, max, size, state);
	////check for launch errors
	cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		printf("Memory initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
		//////goto Error;
	}
	return cudaStatus;
}

////the host keeps its own copy of the default state pointers, which nvcc warns about
#pragma nv_diagnostic push
#pragma nv_diag_suppress 20091
#pragma nv_diag_suppress 20092

////allocates and seeds states on the device. returns NULL on failure.
template <typename State>
__host__ State* _createRandStates(int &size, int seed)
{
	if (size < SMART_RAND_THREADS) {size = SMART_RAND_THREADS;}
	State *states = smartArray<State,smartDevice>(size);
	if (states == NULL) {return NULL;}

	setup_rand_kernel<<<64, 64>>>(states, (unsigned int)size, (unsigned int)seed);
	cudaError_t cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		printf("Random initialization launch failed: %s\n", cudaGetErrorString(cudaStatus));
		smartFree<State>(states,smartDevice);
		return NULL;
	}
	return states;
}

////the default states can be used from the host (launchers) and inside kernels
__host__ inline cudaError_t initDefaultRand(int size = SMART_RAND_THREADS, int seed = time(NULL))
{
	if (_default_rand_initialized) {return cudaSuccess;}

	curandState *states = _createRandStates<curandState>(size, seed);
	if (states == NULL) {return cudaErrorMemoryAllocation;}

	defaultStates = states; ////host side
	rand_size = size;
	_default_rand_initialized = true;
	return cudaMemcpyToSymbol(defaultStates, &states, sizeof(states)); ////device side
}

__host__ inline cudaError_t releaseDefaultRand()
{
	if (!_default_rand_initialized) {return cudaSuccess;}

	cudaError_t cudaStatus = smartFree<curandState>(defaultStates,smartDevice);
	defaultStates = NULL;
	rand_size = 0;
	_default_rand_initialized = false;
	return cudaStatus;
}

__host__ inline cudaError_t initDefaultRand_MRG32k(int size = SMART_RAND_THREADS, int seed = time(NULL))
{
	if (_default_rand_MRG32k_initialized) {return cudaSuccess;}

	curandStateMRG32k3a *states = _createRandStates<curandStateMRG32k3a>(size, seed);
	if (states == NULL) {return cudaErrorMemoryAllocation;}

	defaultMRG32kstate = states; ////host side
	rand_size_MRG32k = size;
	_default_rand_MRG32k_initialized = true;
	return cudaMemcpyToSymbol(defaultMRG32kstate, &states, sizeof(states)); ////device side
}

__host__ inline cudaError_t releaseDefaultRand_MRG32k()
{
	if (!_default_rand_MRG32k_initialized) {return cudaSuccess;}

	cudaError_t cudaStatus = smartFree<curandStateMRG32k3a>(defaultMRG32kstate,smartDevice);
	defaultMRG32kstate = NULL;
	rand_size_MRG32k = 0;
	_default_rand_MRG32k_initialized = false;
	return cudaStatus;
}

#pragma nv_diagnostic pop
