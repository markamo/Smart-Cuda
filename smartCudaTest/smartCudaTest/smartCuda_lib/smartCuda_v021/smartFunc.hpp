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

#include "cuda_runtime.h"
#include "device_launch_parameters.h"


#include "../smartCuda_021.h"

////CORE FUNCTION POINTERS /////
////simple functions for reduction /////
//template <typename T> inline
//__host__ __device__ T smartPlus ( T lhs, T rhs ) { return lhs + rhs; }
//
//template <typename T> inline
//__host__ __device__ T smartMinus ( T lhs, T rhs ) { return lhs - rhs; }
//
//template <typename T> inline
//__host__ __device__ T smartMax ( T lhs, T rhs ) { return (lhs > rhs) ? lhs : rhs; }
//
//template <typename T> inline
//__host__ __device__ T smartMin ( T lhs, T rhs ) { return (lhs < rhs) ? lhs : rhs; }
//
//template <typename T> inline
//__host__ __device__ T smartAve ( T lhs, T rhs ) { return (lhs + rhs) / (T) 2; }

#define REDUCTION_INIT_NONE -1
#define REDUCTION_INIT_ALL_ZEROS 0
#define REDUCTION_INIT_ALL_ONES 1
#define REDUCTION_INIT_FIRST 10
#define REDUCTION_INIT_FIRST_ALL 11
#define REDUCTION_INIT_ALL 22

////#define REDUCTION_INIT_CUSTOM 2

template<typename T>
class smartOperator
{
protected:
	int init_type;

public:
	__host__ __device__
	smartOperator(int _init_type = REDUCTION_INIT_NONE)
	{
		init_type = _init_type;
	}

	__host__ __device__
	int reduction_init_type()
	{
		return init_type;
	}

	__host__ __device__ T operator()();

	//__host__ __device__ T post_op(T results, int size){return results;};
};

template <typename T> 
class smartPlus: public smartOperator<T>
{
public: 
	__host__ __device__
		smartPlus() : smartOperator<T>(REDUCTION_INIT_ALL_ZEROS){;};
	
	__host__ __device__ T operator() ( T lhs, T rhs )  { return lhs + rhs; }

};

template <typename T> 
class smartMultiply: public smartOperator<T>
{
public: 
	__host__ __device__
	smartMultiply() : smartOperator<T>(REDUCTION_INIT_ALL_ONES){;};
	
	__host__ __device__ T operator() ( T lhs, T rhs )  { return lhs * rhs; }

};


template <typename T> 
class smartMax: public smartOperator<T>
{
public: 
	__host__ __device__
	smartMax() : smartOperator<T>(REDUCTION_INIT_FIRST_ALL){;};
	
	__host__ __device__ T operator() ( T lhs, T rhs )  { return (lhs > rhs) ? lhs : rhs; }
};

template <typename T> 
class smartMin: public smartOperator<T>
{
public: 
	__host__ __device__
	smartMin() : smartOperator<T>(REDUCTION_INIT_FIRST_ALL){;};
	
	__host__ __device__ T operator() ( T lhs, T rhs ) { return (lhs < rhs) ? lhs : rhs; }
};

template <typename T> 
class smartOR: public smartOperator<T>
{
public: 
	__host__ __device__
	smartOR() : smartOperator<T>(REDUCTION_INIT_FIRST){;};
	
	__host__ __device__ T operator() ( T lhs, T rhs ) { return lhs || rhs; }
};


template <typename T> 
class smartAND: public smartOperator<T>
{
public: 
	__host__ __device__
	smartAND() : smartOperator<T>(REDUCTION_INIT_FIRST){;};
	
	__host__ __device__ T operator() ( T lhs, T rhs ) { return lhs && rhs; }
};



//////other operators: not to be used for reduction 'cos not associative  and mutual ///////
template <typename T> 
class smartMinus: public smartOperator<T>
{
public: 
	__host__ __device__
		smartMinus() : smartOperator<T>(REDUCTION_INIT_ALL_ZEROS){;};
	
	__host__ __device__ T operator() ( T lhs, T rhs )  { return lhs - rhs; }

};

/////Beta test /////
template <typename T> 
class smartAverage: public smartOperator<T>
{
private: 
	size_t size;
public: 
	__host__ __device__
	smartAverage() : smartOperator<T>(REDUCTION_INIT_FIRST){;};

	//__host__ __device__ T operator() ( T lhs, T rhs ) { return ((lhs + rhs) ); }  ///// total/2 = total>>1;

	//__host__ __device__ T operator() (T results, bool post = false, T _size = 0){return (!post) ? results / (T)_size : results; };

	__host__ __device__ T operator() ( T lhs, T rhs ) { return ((lhs + rhs) /(T) 2 ); }  ///// total/2 = total>>1;

	//__host__ __device__
	//smartAverage(size_t _size) : smartOperator<T>(REDUCTION_INIT_FIRST){size = _size;};
	//__host__ __device__ T operator() ( T lhs, T rhs ) { return ((lhs + rhs) /(T) _size ); }  ///// total/2 = total>>1;

	//__host__ __device__ T post_op(T results, int _size){return results / (T)(_size); };
};


////future implementations ////
//scan, sort, count, etc
//template <typename T> inline
//__host__ __device__ T smartCnt ( T lhs, T rhs ) {  return (lhs == rhs) ? lhs : rhs; }


////BASIC FUNCTION APPLICATION////
/////function pointer version////
template <typename T> __global__
 void appy_func_core(T* dev_Array, const smartSize size, T fn ( T x ) )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		dev_Array[i] = fn(dev_Array[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}

template <typename T> __global__
 void appy_func_core(T* dest, T* src, const smartSize size, T fn ( T x ) )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		dest[i] = fn(src[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}


template <typename T> __global__
 void appy_func_core(T* dest, T* src1, T* src2, const smartSize size, T fn ( T x1, T x2 ) )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		dest[i] = fn(src1[i], src2[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}

////operator overload version///

template <typename T, class Op> __global__
 void appy_func_core(T* dev_Array, const smartSize size, Op fn)
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		dev_Array[i] = fn(dev_Array[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}

template <typename T, class Op> __global__
 void appy_func_core(T* dest, T* src, const smartSize size, Op fn)
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		dest[i] = fn(src[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}


template <typename T, class Op> __global__
 void appy_func_core(T* dest, T* src1, T* src2, const smartSize size, Op fn)
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		dest[i] = fn(src1[i], src2[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}


////TRANSFORMATIONS ////////
////typed transformations
template <typename T, class Op> __global__
 void transfrom_core(T* arr, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}

template <typename T, class Op> __global__
 void transfrom_core(T* arr, T* arr1, T* arr2, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr1[i], arr2[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}

template <typename T, class Op> __global__
 void transfrom_core(T* arr, T* arr1, T* arr2, T* arr3, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr1[i], arr2[i], arr3[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}

template <typename T, class Op> __global__
 void transfrom_core(T* arr, T* arr1, T* arr2, T* arr3, T* arr4, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr1[i], arr2[i], arr3[i], arr4[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}

template <typename T, class Op> __global__
 void transfrom_core(T* arr, T* arr1, T* arr2, T* arr3, T* arr4,  T* arr5, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr1[i], arr2[i], arr3[i], arr4[i], arr5[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}

template <typename T, class Op> __global__
 void transfrom_core(T* arr, T* arr1, T* arr2, T* arr3, T* arr4,  T* arr5,  T* arr6, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr1[i], arr2[i], arr3[i], arr4[i], arr5[i], arr6[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}

template <typename T, class Op> __global__
 void transfrom_core(T* arr, T* arr1, T* arr2, T* arr3, T* arr4,  T* arr5,  T* arr6, T* arr7, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr1[i], arr2[i], arr3[i], arr4[i], arr5[i], arr6[i], arr7[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}


template <typename T, class Op> __global__
 void transfrom_core(T* arr, T* arr1, T* arr2, T* arr3, T* arr4,  T* arr5,  T* arr6, T* arr7, T* arr8, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr1[i], arr2[i], arr3[i], arr4[i], arr5[i], arr6[i], arr7[i], arr8[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}


template <typename T, class Op> __global__
 void transfrom_core(T* arr, T* arr1, T* arr2, T* arr3, T* arr4,  T* arr5,  T* arr6, T* arr7, T* arr8, T* arr9, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr1[i], arr2[i], arr3[i], arr4[i], arr5[i], arr6[i], arr7[i], arr8[i], arr9[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}


////typed transformations
template <typename T, class Op> __global__
 void transfrom_core_t(T* arr, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}

template <typename T, typename T1, typename T2, class Op> __global__
 void transfrom_core_t(T* arr, T1* arr1, T2* arr2, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr1[i], arr2[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}

template <typename T, typename T1, typename T2,  typename T3, class Op> __global__
 void transfrom_core_t(T* arr, T1* arr1, T2* arr2, T3* arr3, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr1[i], arr2[i], arr3[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}

template <typename T, typename T1, typename T2,  typename T3, typename T4, class Op> __global__
 void transfrom_core_t(T* arr, T1* arr1, T2* arr2, T3* arr3, T4* arr4, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr1[i], arr2[i], arr3[i], arr4[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}

template <typename T, typename T1, typename T2,  typename T3, typename T4, typename T5, class Op> __global__
 void transfrom_core_t(T* arr, T1* arr1, T2* arr2, T3* arr3, T4* arr4,  T5* arr5, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr1[i], arr2[i], arr3[i], arr4[i], arr5[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}

template <typename T, typename T1, typename T2,  typename T3, typename T4, typename T5, typename T6, class Op> __global__
 void transfrom_core_t(T* arr, T1* arr1, T2* arr2, T3* arr3, T4* arr4,  T5* arr5,  T6* arr6, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr1[i], arr2[i], arr3[i], arr4[i], arr5[i], arr6[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}

template <typename T, typename T1, typename T2,  typename T3, typename T4, typename T5, typename T6, typename T7, class Op> __global__
 void transfrom_core_t(T* arr, T1* arr1, T2* arr2, T3* arr3, T4* arr4,  T5* arr5,  T6* arr6, T7* arr7, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr1[i], arr2[i], arr3[i], arr4[i], arr5[i], arr6[i], arr7[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}


template <typename T, typename T1, typename T2,  typename T3, typename T4, typename T5, typename T6, typename T7, typename T8, class Op> __global__
 void transfrom_core_t(T* arr, T1* arr1, T2* arr2, T3* arr3, T4* arr4,  T5* arr5,  T6* arr6, T7* arr7, T8* arr8, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr1[i], arr2[i], arr3[i], arr4[i], arr5[i], arr6[i], arr7[i], arr8[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}


template <typename T, typename T1, typename T2,  typename T3, typename T4, typename T5, typename T6, typename T7, typename T8, typename T9, class Op> __global__
 void transfrom_core_t(T* arr, T1* arr1, T2* arr2, T3* arr3, T4* arr4,  T5* arr5,  T6* arr6, T7* arr7, T8* arr8, T9* arr9, const smartSize size, Op fn )
{	
	smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
	while(i < size)
	{
		arr[i] = fn(arr1[i], arr2[i], arr3[i], arr4[i], arr5[i], arr6[i], arr7[i], arr8[i], arr9[i]);
		i += blockDim.x * gridDim.x;
	}  	
	
}

/////REDUCTION FUNCTIONS////////

template<typename T, class Op>
__KERNEL__ void
smartReduce_core2( T *out, const T *in, size_t N,  Op fn )
{
	////declared with one fixed type, because it is shared by the kernels of every T
	extern __shared__ double sPartialsMemory[];
	T* sPartials = (T*)sPartialsMemory;
	int tid = threadIdx.x;
	T sum =  0; ////in[0];
	//if(gid < N)
	{
		int init_all = fn.reduction_init_type();
		////first element this thread reduces, or the first of its block if it has none
		size_t block_first = (size_t)blockIdx.x * blockDim.x;
		T first = in[(block_first + tid < N) ? block_first + tid : block_first];
		//if (init_all == 1) {sum = in[0]; sPartials[tid] =  in[0];}
		
		switch (init_all)
		{
		case REDUCTION_INIT_NONE:
			break;
		case REDUCTION_INIT_ALL_ZEROS:
			{sum = 0; sPartials[tid] = 0;}
			break;
		case REDUCTION_INIT_ALL_ONES:
			{sum = 1; sPartials[tid] =  1;}
			break;
		case REDUCTION_INIT_FIRST:
			{sum = first; sPartials[tid] = first;}
			break;
		case REDUCTION_INIT_FIRST_ALL:
			{sum = in[blockIdx.x*blockDim.x]; sPartials[tid] =  in[blockIdx.x*blockDim.x];}
			break;
		case REDUCTION_INIT_ALL:
			{sum = first; sPartials[tid] = first;}
			break;
		default:
			break;
		}
		
		__syncthreads();

		for (size_t i = blockIdx.x*blockDim.x + tid;  i < N; i += blockDim.x*gridDim.x ) 
		{		
			sum = fn (sum, in[i]);      
		}

		sPartials[tid] = sum;
		//sPartials[tid] = fn(sPartials[tid], sum);
		__syncthreads();

		for ( int activeThreads = blockDim.x>>1; activeThreads; activeThreads >>= 1 ) 
		{
			if ( tid < activeThreads ) 
			{
				//sPartials[tid] = sum;
				sPartials[tid] = fn( sPartials[tid], sPartials[tid+activeThreads]);    
			}
			__syncthreads();
		}
	

		if ( tid == 0 ) 
		{
			out[blockIdx.x] = sPartials[0]; ////fn(sPartials[0],true, num_elements);
			//printf("last sum %e\t%e\t%d\n",  sPartials[0], out[blockIdx.x] , num_elements);
		}
	}
}

template<typename T, class Op>
void smartReduce_kl(T *answer, T *partial, const T *in, size_t N, int numBlocks, int numThreads, Op fn ) ////kl - kernel lancher
{
	////the kernel folds each block in halves, so the block size has to be a power of two
	int threads = 1;
	while (threads * 2 <= numThreads) {threads *= 2;}
	numThreads = threads;

    if ( N < (size_t)numBlocks*numThreads ) 
	{
        numBlocks = (N+numThreads-1)/numThreads;
    }

	//printf ("Launch %i\n", 1);
    smartReduce_core2<T,Op><<< numBlocks, numThreads, numThreads * sizeof(T)>>>(partial, in, N, fn );
	//cudaDeviceSynchronize();
	//printf ("Launch %i\n", 2);
    smartReduce_core2<T,Op><<< 1, numThreads, numThreads * sizeof(T)>>>(answer, partial, numBlocks, fn );
	cudaDeviceSynchronize();
}


/////BLOCK REDUCTIONS (SUM AND MUL) ////////
////fixed launch sizes: one partial result per block, then a single block combines them
const int sharedNumBlocks = 1024;
const int sharedNumThreads = 256;
const int halfSize = 2;

////device buffers for the partial results, one per type. allocated on first use.
template <typename T> inline T* &_smartReduceBuffer()  { static T* buffer = NULL; return buffer; } ////SUM
template <typename T> inline T* &_smartReduceBufferM() { static T* buffer = NULL; return buffer; } ////MUL

////the pointer argument only selects the type, e.g. initSmartReduceParams((float*)0)
template <typename T> inline void initSmartReduceParams(T* reduceType)
{
	if (_smartReduceBuffer<T>() == NULL) {_smartReduceBuffer<T>() = smartArray<T,smartDevice>(sharedNumBlocks);}
}

template <typename T> inline void initSmartReduceParamsM(T* reduceType)
{
	if (_smartReduceBufferM<T>() == NULL) {_smartReduceBufferM<T>() = smartArray<T,smartDevice>(sharedNumBlocks);}
}

template <typename T> inline void releaseSmartReduceParams(T* reduceType)
{
	if (_smartReduceBuffer<T>() != NULL) {smartDeviceFree(_smartReduceBuffer<T>()); _smartReduceBuffer<T>() = NULL;}
}

template <typename T> inline void releaseSmartReduceParamsM(T* reduceType)
{
	if (_smartReduceBufferM<T>() != NULL) {smartDeviceFree(_smartReduceBufferM<T>()); _smartReduceBufferM<T>() = NULL;}
}

template <typename T> inline void resetSmartReduceParams(T* reduceType)
{
	if (_smartReduceBuffer<T>() != NULL) {cudaMemset(_smartReduceBuffer<T>(), _MEMSET_INIT_VAL_, sharedNumBlocks * sizeof(T));}
}

////blockSize must be the number of threads per block of the launch
template<typename T, const int blockSize>
__KERNEL__ void kernel_smartBlockReduceSUM(T* in_arr, T* p_arr, smartSize size)
{
	__shared__ T shared_arr[blockSize];
	T res = 0;
	int idx = __local_index(0);

	for (smartSize i = __global_index(0); i < size; i += __stride(0)) {res += in_arr[i];}

	shared_arr[idx] = res;
	__syncthreads();

	if (idx == 0)
	{
		T sum = 0;
		for (int i = 0; i < blockSize; i++) sum += shared_arr[i];
		p_arr[__block_index(0)] = sum;
	}
}

template<typename T, const int blockSize>
__KERNEL__ void kernel_smartBlockReduceMUL(T* in_arr, T* p_arr, smartSize size)
{
	__shared__ T shared_arr[blockSize];
	T res = 1;
	int idx = __local_index(0);

	for (smartSize i = __global_index(0); i < size; i += __stride(0)) {res *= in_arr[i];}

	shared_arr[idx] = res;
	__syncthreads();

	if (idx == 0)
	{
		T prod = 1;
		for (int i = 0; i < blockSize; i++) prod *= shared_arr[i];
		p_arr[__block_index(0)] = prod;
	}
}

////d_data and d_results are device arrays. the result is ready after the next synchronization.
template <typename T> inline void smartBlockReduceSUM(T* d_data, T* d_results, smartSize arr_size)
{
	const int newBlockSize = sharedNumThreads / halfSize;
	initSmartReduceParams(d_data);
	kernel_smartBlockReduceSUM<T, sharedNumThreads><<<sharedNumBlocks, sharedNumThreads>>>(d_data, _smartReduceBuffer<T>(), arr_size);
	kernel_smartBlockReduceSUM<T, newBlockSize><<<1, newBlockSize>>>(_smartReduceBuffer<T>(), d_results, sharedNumBlocks);
}

template <typename T> inline void smartBlockReduceMUL(T* d_data, T* d_results, smartSize arr_size)
{
	const int newBlockSize = sharedNumThreads / halfSize;
	initSmartReduceParamsM(d_data);
	kernel_smartBlockReduceMUL<T, sharedNumThreads><<<sharedNumBlocks, sharedNumThreads>>>(d_data, _smartReduceBufferM<T>(), arr_size);
	kernel_smartBlockReduceMUL<T, newBlockSize><<<1, newBlockSize>>>(_smartReduceBufferM<T>(), d_results, sharedNumBlocks);
}


/////BETA REDUCTION FUNCTIONS ////

////copies a host array to the device, reduces it there and returns the result
template <typename T, class Op>
T smartReduceHostOnDevice_beta(T* in_arr, smartSize num_elements, int block_size,  Op fn )
{
	const int num_blocks = 64;
	if (block_size > 1024) {block_size = 1024;}
	if (block_size < 1) {block_size = 1;}

	smartArrayWrapper<T,smartDevice> DEV_ARR(smartArray<T,smartDevice>(num_elements), num_elements, scopeLocal);
	smartArrayWrapper<T,smartDevice> D_SUMS(smartArray<T,smartDevice>(num_blocks), num_blocks, scopeLocal);
	smartArrayWrapper<T,smartDevice> D_RESULT(smartArray<T,smartDevice>(1), 1, scopeLocal);

	DEV_ARR.copy(in_arr,num_elements,smartHost);
	smartReduce_kl(D_RESULT.inner_ptr(), D_SUMS.inner_ptr(), DEV_ARR.inner_ptr(), (size_t)num_elements, num_blocks, block_size, fn);

	T result = T();
	smartCopyDevice2Host<T>(&result, D_RESULT.inner_ptr(), 1);
	return result;
}
