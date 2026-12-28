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
#include <limits>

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

////the default states are created once and shared by all source files of the program.
////defaultStates and defaultMRG32kstate above are this file's links to them, for use in kernels.
template <typename State> inline State* &_sharedRandStates() { static State *states = NULL; return states; }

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

////one random value of type T. double uses a double precision draw
template <typename T> struct smartUniform
{
	template <typename State> __device__ static T get(State *state) { return (T) curand_uniform(state); }
};
template <> struct smartUniform<double>
{
	template <typename State> __device__ static double get(State *state) { return curand_uniform_double(state); }
};

////one random value between lower and upper
template <typename T, bool is_integer> struct smartUniformRange ////floating point
{
	template <typename State> __device__ static T get(State *state, T lower, T upper)
	{
		return lower + smartUniform<T>::get(state) * (upper - lower);
	}
};
template <typename T> struct smartUniformRange<T, true> ////integers: lower is included, upper is not
{
	template <typename State> __device__ static T get(State *state, T lower, T upper)
	{
		if (upper <= lower) return lower;
		////unsigned 64-bit arithmetic, so that wide and negative ranges do not overflow
		unsigned long long range = (unsigned long long)upper - (unsigned long long)lower;
		unsigned long long offset = (unsigned long long)(curand_uniform_double(state) * (double)range);
		if (offset >= range) offset = range - 1; ////the draw can be exactly 1
		return (T)((unsigned long long)lower + offset);
	}
};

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
		result[id] = smartUniform<T>::get(&localState);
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
		result[id] = smartUniformRange<T, std::numeric_limits<T>::is_integer>::get(&localState, lower, upper);
		id += blockDim.x * gridDim.x;
	}

	/* Copy state back to global memory, so the next call continues the sequence */
	state[state_id] = localState;	
}


template <typename T, typename State>
__device__ 
inline T unif_grand(State *state,  int id)
{
	return smartUniform<T>::get(&state[id]);
}


template <typename T, typename State>
__device__ 
inline T unif_grand(State &state)
{
	return smartUniform<T>::get(&state);
}


////checks shared by the launchers below
__host__ inline bool _validRandStates(const void *state)
{
	if (state != NULL) {return true;}
	printf("Random states are not initialized. Call initDefaultRand() or initDefaultRand_MRG32k() first\n");
	return false;
}

__host__ inline cudaError_t _randLaunchStatus()
{
	cudaError_t cudaStatus = cudaGetLastError();
	if (cudaStatus != cudaSuccess) {
		printf("Random number launch failed: %s\n", cudaGetErrorString(cudaStatus));
	}
	return cudaStatus;
}

////LAUNCHERS. state needs at least SMART_RAND_THREADS elements.
////smartRandu: values between 0 and 1. for integers use smartRandr, since all values between 0 and 1 become 0.
////smartRandr: values between min and max. for integers, min is included and max is not.

////default generator (XORWOW)
template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize size, curandState *state = _sharedRandStates<curandState>())
{
	if (!_validRandStates(state)) {return cudaErrorInvalidValue;}
	generate_uniform_kernel<<<64, 64>>>(dev_Array, size, state);
	return _randLaunchStatus();
}

template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize sizeX, const smartSize sizeY, curandState *state = _sharedRandStates<curandState>())
{
	return smartRandu(dev_Array, sizeX * sizeY, state);
}

template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize sizeX, const smartSize sizeY, const smartSize sizeZ, curandState *state = _sharedRandStates<curandState>())
{
	return smartRandu(dev_Array, sizeX * sizeY * sizeZ, state);
}

template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize sizeX, const smartSize sizeY, const smartSize sizeZ, const smartSize sizeW, curandState *state = _sharedRandStates<curandState>())
{
	return smartRandu(dev_Array, sizeX * sizeY * sizeZ * sizeW, state);
}

template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize size, curandState *state = _sharedRandStates<curandState>())
{
	if (!_validRandStates(state)) {return cudaErrorInvalidValue;}
	generate_uniform_range_kernel<<<64, 64>>>(dev_Array, min, max, size, state);
	return _randLaunchStatus();
}

template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize sizeX, const smartSize sizeY, curandState *state = _sharedRandStates<curandState>())
{
	return smartRandr(dev_Array, min, max, sizeX * sizeY, state);
}

template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize sizeX, const smartSize sizeY, const smartSize sizeZ, curandState *state = _sharedRandStates<curandState>())
{
	return smartRandr(dev_Array, min, max, sizeX * sizeY * sizeZ, state);
}

template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize sizeX, const smartSize sizeY, const smartSize sizeZ, const smartSize sizeW, curandState *state = _sharedRandStates<curandState>())
{
	return smartRandr(dev_Array, min, max, sizeX * sizeY * sizeZ * sizeW, state);
}

////MRG32k3a: pass defaultMRG32kstate or your own states
template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize size, curandStateMRG32k3a *state)
{
	if (!_validRandStates(state)) {return cudaErrorInvalidValue;}
	generate_uniform_kernel<<<64, 64>>>(dev_Array, size, state);
	return _randLaunchStatus();
}

template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize sizeX, const smartSize sizeY, curandStateMRG32k3a *state)
{
	return smartRandu(dev_Array, sizeX * sizeY, state);
}

template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize sizeX, const smartSize sizeY, const smartSize sizeZ, curandStateMRG32k3a *state)
{
	return smartRandu(dev_Array, sizeX * sizeY * sizeZ, state);
}

template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize sizeX, const smartSize sizeY, const smartSize sizeZ, const smartSize sizeW, curandStateMRG32k3a *state)
{
	return smartRandu(dev_Array, sizeX * sizeY * sizeZ * sizeW, state);
}

template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize size, curandStateMRG32k3a *state)
{
	if (!_validRandStates(state)) {return cudaErrorInvalidValue;}
	generate_uniform_range_kernel<<<64, 64>>>(dev_Array, min, max, size, state);
	return _randLaunchStatus();
}

template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize sizeX, const smartSize sizeY, curandStateMRG32k3a *state)
{
	return smartRandr(dev_Array, min, max, sizeX * sizeY, state);
}

template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize sizeX, const smartSize sizeY, const smartSize sizeZ, curandStateMRG32k3a *state)
{
	return smartRandr(dev_Array, min, max, sizeX * sizeY * sizeZ, state);
}

template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize sizeX, const smartSize sizeY, const smartSize sizeZ, const smartSize sizeW, curandStateMRG32k3a *state)
{
	return smartRandr(dev_Array, min, max, sizeX * sizeY * sizeZ * sizeW, state);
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

////call once per program: the states are kept, and every random call continues their sequence.
////calling it again keeps the existing states and ignores size and seed. a source file whose kernels use
////defaultStates directly must call it too, to link that file's kernels to the shared states.
__host__ static inline cudaError_t initDefaultRand(int size = SMART_RAND_THREADS, int seed = time(NULL))
{
	curandState* &states = _sharedRandStates<curandState>();
	if (states == NULL) {states = _createRandStates<curandState>(size, seed);}
	if (states == NULL) {return cudaErrorMemoryAllocation;}

	defaultStates = states; ////host side
	return cudaMemcpyToSymbol(defaultStates, &states, sizeof(states)); ////device side
}

////frees the shared states for the whole program
__host__ static inline cudaError_t releaseDefaultRand()
{
	curandState* &states = _sharedRandStates<curandState>();
	defaultStates = NULL;
	if (states == NULL) {return cudaSuccess;}

	cudaError_t cudaStatus = smartFree<curandState>(states,smartDevice);
	states = NULL;
	return cudaStatus;
}

__host__ static inline cudaError_t initDefaultRand_MRG32k(int size = SMART_RAND_THREADS, int seed = time(NULL))
{
	curandStateMRG32k3a* &states = _sharedRandStates<curandStateMRG32k3a>();
	if (states == NULL) {states = _createRandStates<curandStateMRG32k3a>(size, seed);}
	if (states == NULL) {return cudaErrorMemoryAllocation;}

	defaultMRG32kstate = states; ////host side
	return cudaMemcpyToSymbol(defaultMRG32kstate, &states, sizeof(states)); ////device side
}

////frees the shared states for the whole program
__host__ static inline cudaError_t releaseDefaultRand_MRG32k()
{
	curandStateMRG32k3a* &states = _sharedRandStates<curandStateMRG32k3a>();
	defaultMRG32kstate = NULL;
	if (states == NULL) {return cudaSuccess;}

	cudaError_t cudaStatus = smartFree<curandStateMRG32k3a>(states,smartDevice);
	states = NULL;
	return cudaStatus;
}

#pragma nv_diagnostic pop
