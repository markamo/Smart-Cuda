![Smart CUDA](http://markamo.github.io/Smart-Cuda/logo.png)
# Welcome to Smart CUDA Library Project Page

***

Smart CUDA library is a lightweight C/C++ wrapper of the CUDA runtime API for productive natural-like CUDA programming. Smart CUDA follows the natural CUDA programming style; however, it provides low level abstraction to allow for a more convenient programming. In this way, Smart CUDA enhances developer productivity while attaining very high performance. Smart CUDA integrates seamlessly with C/C++ arrays and pointers, STL vector, and Thrust arrays. Smart CUDA only wraps the data on the device and host, therefore data on the host and device can have several wrappers and different views. This makes it very flexible, and allows easy integration with other platform and libraries.

# Why Smart CUDA library? 
Even though I am relatively new to C/C++ and CUDA programming, I realized that a lightweight wrapper could boost gpu programming productivity. Thus, I developed several wrappers that preserved the natural programming style as I went through the CUDA Programming Guide. Smart CUDA is the compilation of the basic wrappers I have currently developed. Smart CUDA library is meant to complement the efforts of other libraries such as [Thrust](http://thrust.github.io/) and [VexCL](http://ddemidov.github.io/vexcl) and help boost gpu programming productivity.

***

# FEATURES

## Header-only library
```C++
#include "smartCuda_lib/smartCuda.h" ////include current version of smartCuda

```

## Building the demo and tests
Tested on Linux with CUDA 12.0 and 13.1. Requires CMake 3.18 or later.
```
cmake -B build
cmake --build build
./build/smartCudaDemo
ctest --test-dir build
```
`./build/smartCudaTests large` also tests an array of more than 2^31 elements, using 2 GB of host memory.

To use the library in your own CMake project, call `add_subdirectory` on this folder and link to `smartCuda`. Otherwise add `smartCudaTest/smartCudaTest` to your include path. See [CHANGELOG.md](CHANGELOG.md) for what changed in each version.

## Minimal Learning
**Only two things to learn: Smart Array and Smart Array Wrapper.** The Smart Array is for data allocation and Smart Array Wrapper is for management of allocated data.

```C++
//// memory and data allocation 
//// smartArray has overloads for allocating up to 4D data
template <typename T, int mem_loc> 
	inline T* smartArray(smartSize sizeX); ////smartSize is a signed 64-bit integer
	
template <typename T, int mem_loc> 
	inline T* smartArray( smartSize sizeX, cudaError_t &cudaStatus);

//// smartArray wrapper wraps arrays on cpu and gpu memories for convenient access and management
template <typename T, int mem_loc> 
	class smartArrayWrapper{};
```
***
# Smart Array
## Easy Memory Allocation
```C++
cudaError_t cudaStatus = cudaSuccess;
const int arraySize = 100000;
int* h_a = smartArray<int,smartHost>(arraySize); ////pageable host memory
int* hp_a = smartArray<int,smartPinnedHost>(arraySize); ////pinned host memory
int* d_a = smartArray<int,smartDevice>(arraySize); ////device memory 
```

## Multidimensional array allocation (up to 4D)
```C++
const int lenX = 10;
const int lenY = 20;
const int lenZ = 5;
const int lenW = 3;

////allocation on CPU
int* h_1D = smartArray<int,smartHost>(lenX);
int* h_2D = smartArray<int,smartHost>(lenX, lenY);
int* h_3D = smartArray<int,smartHost>(lenX, lenY, lenZ);
int* h_4D = smartArray<int,smartHost>(lenX, lenY, lenZ, lenW);

////allocation on GPU
int* d_1D = smartArray<int,smartDevice>(lenX);
int* d_2D = smartArray<int,smartDevice>(lenX, lenY);
int* d_3D = smartArray<int,smartDevice>(lenX, lenY, lenZ);
int* d_4D = smartArray<int,smartDevice>(lenX, lenY, lenZ, lenW);

////use of inline array to allocate memory in kernels
int* arr = smartArray<int,smartInlineArray>(arr_size); //create an inline array of size arr_size;
...
__global__ void testKernel(int arr_size)
{
    int* arr = smartArray<int,smartInlineArray>(arr_size); //create an inline array of size arr_size;
    ...
   smartInlineArrayFree(arr);

}
...
```
***

# Smart Array Wrapper
## Convenient wrapper for data management
```C++
...
////wrap array on host
smartArrayWrapper<int,smartHost> wHa(h_a,arraySize,scopeLocal);  
smartArrayWrapper<int,smartHost> wHb(h_b,arraySize,scopeLocal);
smartArrayWrapper<int,smartHost> wHc(h_c,arraySize,scopeLocal);

////wrap array on device
smartArrayWrapper<int,smartDevice> wDa(d_a,arraySize,scopeLocal);
smartArrayWrapper<int,smartDevice> wDb(d_b,arraySize,scopeLocal);
smartArrayWrapper<int,smartDevice> wDc(d_c,arraySize,scopeLocal);

/////alternative wrap method
smartArrayWrapper<int,smartHost> wHa1;
wHa1.wrap(h_a,arraySize,scopeGlobal);
...

////access the underlying array using the object.inner_ptr()

......
__global__ void addKernel(int *c, const int *a, const int *b)
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
    c[i] = a[i] + b[i];
	i += blockDim.x * gridDim.x;
}

....
////access the underlying array using the object.inner_ptr()
addKernel<<<16, 16>>>(wDc.inner_ptr(), wDa.inner_ptr(), wDb.inner_ptr());

```


## Seamless data transfers between CPU and GPU
```C++
...
////wrap array on host
smartArrayWrapper<int,smartHost> wHa(h_a,arraySize,scopeLocal);  
smartArrayWrapper<int,smartHost> wHb(h_b,arraySize,scopeLocal);
smartArrayWrapper<int,smartHost> wHc(h_c,arraySize,scopeLocal);

////wrap array on device
smartArrayWrapper<int,smartDevice> wDa(d_a,arraySize,scopeLocal);
smartArrayWrapper<int,smartDevice> wDb(d_b,arraySize,scopeLocal);
smartArrayWrapper<int,smartDevice> wDc(d_c,arraySize,scopeLocal);

////transfer data from host to device 
wDa = wHa; ////quick data transfer

////copy method has extended support and overloads for other data types
wDb.copy(wHb); 
...
wDa.copy(wHa.inner_ptr(),wHa.getlen(),wHa.getType());
wDb.copy(wHb.inner_ptr(),wHb.getlen(),wHb.getType());
....
////do some work on the GPU


////transfer data back to CPU
wHc = wDc; 

```

## Local and Global scopes for automatic memory deallocation
The scope says who owns the memory, and so who frees it. With `scopeLocal`, the wrapper cleans up automatically. With `scopeGlobal`, the memory outlives the current scope, so you must clean it up later: call `destroy()` or `smartFree`, or set `__clean_globals = ON` before the last wrapper goes out of scope. With `scopeBorrowed`, someone else manages the memory and the wrapper leaves it alone.

| Scope | Use it when | Freed when the wrapper goes out of scope | Freed by `destroy()` or `smartFree` |
|---|---|---|---|
| `scopeLocal` | the memory is only needed here | yes | yes |
| `scopeGlobal` (default) | the memory is needed after this scope | only if `__clean_globals` is `ON` | yes |
| `scopeBorrowed` | the memory belongs to someone else | never | never |

Copies of a wrapper, slices, and wrappers made with `wrap(otherWrapper)`, `wrapView` or `wrapSTL` never free the memory either. Use `scopeLocal` only once for each piece of memory, and only for memory allocated with `smartArray`, `malloc` (host), `cudaMalloc` (device) or `cudaMallocHost` (pinned).

### Wrapping memory from other code
The memory does not have to come from Smart CUDA. Wrap any existing pointer with `scopeBorrowed`, use the wrapper's features, and leave the memory as it was:
```C++
void addOne(int* d_data, int n) ////allocated by the caller
{
    smartArrayWrapper<int,smartDevice> w(d_data, n, scopeBorrowed);
    addOneKernel<<<1, 64>>>(w);
} ////the wrapper is gone, and d_data still belongs to the caller
```

### Memory locations
| Location | Memory | Usable in kernels |
|---|---|---|
| `smartHost` | normal CPU memory | no |
| `smartPinnedHost` | page-locked CPU memory, faster to copy | yes, if wrapped as `smartDevice` |
| `smartDevice` | GPU memory | yes |
| `smartInlineArray` | allocated inside a kernel | yes, only in that kernel |

Memory from `cudaMallocManaged` can be wrapped as `smartDevice`. Texture, surface, constant and shared memory are not supported yet.

### Example
```C++
...
const int arraySize = 1000;
int* h_1 = smartArray<int,smartHost>(arraySize);
int* h_2 = smartArray<int,smartHost>(arraySize);
{
    ////wrap host and device data
    ////use scopeLocal for managing data that is for local scopes
    ////memory is automatically freed when the wrapper goes out of scope    
    smartArrayWrapper<int,smartHost> wLocal(h_1,arraySize,scopeLocal); 

    ...
    ////use scopeGlobal for managing data that is for global scopes
    smartArrayWrapper<int,smartHost> wGlobal(h_2,arraySize,scopeGlobal);
    ....
    /////do some work
    ....
}//// data for h_1 automatically deleted because it is local scope. 
//// data for h_2 is preserved because it is global to the scope created. 

//// h_1 must be reinitialized before used again
h_1 = smartArray<int,smartHost>(arraySize);

smartArrayWrapper<int,smartHost> w2(h_1,arraySize,scopeGlobal); 
////do some work
...
////manual deletion of allocated memory
w2.destroy();

....
////use __clean_globals = ON/OFF to clean global scope wrappers when they get out of their current scope
...
Error:
    cudaFree(dev_c);
    cudaFree(dev_a);
    cudaFree(dev_b);
    
    return cudaStatus;

///// can be replaced by 
...
Error:
    __clean_globals = ON; //// delete global wrappers and their underlying data
   //__clean_globals = OFF; //// preserve the data that the global wrappers are pointing to

    return cudaStatus;
```


## Aliases for Thread Indexing  

```C++
//// alias for __global__ 
#define __KERNEL__ __global__ 

////indexing along one dimension x,y,z = 0,1,2. default index is along the x dimension (0)
 // alias for threadIdx.x;
__device__ inline int __local_index(int dim = 0);

 // alias for blockIdx.x * blockDim.x + threadIdx.x;
__device__ inline int __global_index(int dim = 0);

 // alias for blockIdx.x;
__device__ inline int __block_index(int dim = 0);
__device__ inline int __group_index(int dim = 0);

 // alias for gridDim.x * blockDim.x;
__device__ inline int __stride(int dim = 0);

////alias functions for size of threads and blocks along the x, y, z and total size in all dimensions (i.e. 0,1,2,-1). The default is the total size along all dimensions (-1).

 // alias for gridDim.x;
__device__ inline int __num_blocks(int dim = -1 );
__device__ inline int __num_groups(int dim = -1);

 // alias for gridDim.x;
__device__ inline int __block_size(int dim = -1);
__device__ inline int __group_size(int dim = -1);
__device__ inline int __local_size(int dim = -1);

 // alias for gridDim.x * blockDim.x;
__device__ inline int __launch_size(int dim = -1);
__device__ inline int __global_size(int dim = -1);

``` 


## Indexing and Data Access (up to 4D) 
```C++
...
const int lenX = 100;
const int lenY = 100;

smartArrayWrapper<int,smartDevice> wA(d_a,lenX, lenY,scopeLocal);
smartArrayWrapper<int,smartDevice> wB(d_b,lenX, lenY,scopeLocal);
smartArrayWrapper<int,smartDevice> wC(d_c,lenX, lenY,scopeLocal);

int i = threadIdx.x + blockIdx.x * blockDim.x;
int j = threadIdx.y + blockIdx.y * blockDim.y;

////the following gives the same results
//// traditional CUDA style
////d_c[i + j * lenX] = d_a[i + j * lenX] * d_b[i + j * lenX]; 
//// traditional CUDA style possible with smart array wrapper
////wC[i + j * lenX] = wA[i + j * lenX] * wB[i + j * lenX]; 
////wC(i + j * lenX) = wA(i + j * lenX) * wB(i + j * lenX); 
////convenient indexing
wC(i,j) = wA(i,j) * wB(i,j); 

////supports upto 4 dimensions 
smartArrayWrapper<int,smartDevice> w4(d_a,lenX, lenY, lenZ, lenW, scopeLocal);
int results = w4(5,5,5,5);

////access the nth data element 
int results = w4[117];

```


## Customized Views of Pre-Allocated Data (up to 4D) 
```C++
...
const int arraySize = 1000;
int* h_1 = smartArray<int,smartHost>(arraySize);
...
////wrap array on host
smartArrayWrapper<int,smartHost> wView2D(h_1,arraySize,scopeLocal);  
wView2D.setViewDim(100,10); //// view 1D array as a 2D 100 * 10 array
int temp = wView2D.viewAt(50,5); //// get data at 50,10 of the view (up to 4D view)
int temp2 = wView2D.viewAt_2D(45,2); //// alternative view method (only 2D view)

smartArrayWrapper<int,smartHost> wView3D(h_1,arraySize,scopeLocal);
wView3D.setViewDim(10,10,10); //// view 1D array as a 3D 10 * 10 * 10 array
int temp3 = wView3D.viewAt(5,5,5); //// get data at 5,5,5 of the view (up to 4D view)
int temp4 = wView3D.viewAt_3D(4,5,2); //// alternative view method (only 3D view)

////access the original array 
//// the setViewDim and viewAt methods do not modify the layout of the array
int temp5 = wView3D[150]; ////access the original h_1 array at index 150 using []
int temp6 = wView2D(300); ////access the original h_1 array at index 300 using ()
...
```

## Slices
`slice`, `sliceY`, `sliceZ` and `sliceW` return a view of the same data, without copying. They also work inside kernels.
```C++
smartArrayWrapper<int,smartDevice> wA(d_a, lenX, lenY, scopeLocal);

smartArrayWrapper<int,smartDevice> part = wA.slice(20, 10); ////10 elements, starting at element 20
smartArrayWrapper<int,smartDevice> rows = wA.sliceY(2, 3); ////rows 2, 3 and 4
rows = wHb; ////copies wHb into rows 2 to 4 of wA
```
`sliceY` is for 2D arrays, `sliceZ` takes planes of 3D arrays and `sliceW` takes volumes of 4D arrays. Slices never free the data, and must not be used after the original array is freed.

`copySlice` copies any box, given as a start and a count for each dimension, into a separate array. The source and destination can each be on the CPU or the GPU.
```C++
////columns 5 to 8 of rows 2 to 4, from the GPU to the CPU
smartArrayWrapper<int,smartHost> wBox(smartArray<int,smartHost>(4, 3), 4, 3, scopeLocal);
wA.copySlice(wBox, 5, 4, 2, 3);
```
A range outside the array prints a message. The slice methods then return an empty wrapper, and `copySlice` returns an error without copying.

## Navigation (up to 4D indexing) 
**Navigation using PEEK, SEEK, and ADV(advance)**
```C++
...
const int arraySize = 1000;
int* d_1 = smartArray<int,smartDevice>(arraySize);
...
////wrap array on device
smartArrayWrapper<int,smartDevice> wNav(d_1,arraySize,scopeLocal);  
...
////navigate through the data 
////peek examples
int peek1 = wNav.peek(); ////get the next data without moving the data access position
int peek5 = wNav.peek(5); ////get the next 5th position data without moving the data access position
int peek_3 = wNav.peek(-3); ////get the previous 3rd position data without moving the data access position
...
////adv examples
int adv1= wNav.adv(); ////move to the next data and return a reference to the data
int adv5 = wNav.adv(5); ////move to the next 5th position data and return a reference
int adv_3 = wNav.adv(-3); ////move to the previous 3rd position data and return a reference

...
////seek examples
int seek1 = wNav.seek(); ////move to the next data and return a reference to the data
int seek5 = wNav.seek(5); ////move to the 5th position data and return a reference
int seek_3 = wNav.seek(3); ////move to the 3rd position data and return a reference ////negative index not allow
...

```

Peeking outside the array prints a message and returns `T()`, which is 0 for numbers. A move that would leave the array prints a message, keeps the current position and returns the current element. `seek4_ref` and `adv4_ref` return `NULL` instead.

After a move, `pos()` is the position in memory order and `ix`, `iy`, `iz`, `iw` are the position in each dimension (`vpos()` and `vix`...`viw` for views). Moving past the end of a row continues in the next row. Accessing elements with `()` or `[]` changes `pos()`, but not `ix`...`iw`.

**Navigation using PEEK4, SEEK4, and ADV4(advance4)**
```C++
....
/////other peek, seek and adv methods
////peek4(),seek4(),adv4() uses convenient indexing to navigate the data as above
int seek4 = wNav.seek4(2,5,1,3); ////move to the 2,5,1,3 position data and return a reference
int adv4 = wNav.adv4(-3,1,2); ////move to -3,1,2 position from the current index data and return a reference
int peek4 = wNav.peek4(5,7); ////get the data at index 5,7 from the current position without moving the data access position
...

```

**Navigation on Customized Views VPEEK(), VPEEK4(), VSEEK(), VSEEK4(), VADV(), and VADV4()**
```C++
....
/////navigation on customized views: vpeek(), vseek() and vadv() methods
////vpeek4(),vseek4(),vadv4() uses convenient indexing to navigate customized views

...
cvNav.setViewDim(10,10,...,...); //// set a customized array view 

...
/////navigating customized views
int cseek = cvNav.vseek(); ////move to the next data and return a reference to the data
int cadv = cvNav.vadv(8); ////move to the 8th position data and return a reference
int cpeek = cvNav.vpeek(3); ////return data value at position 3 from current location

...
////multidimensional navigation of customized views
int cvseek4 = cvNav.vseek4(2,1,4,6); ////move to the 2,1,4,6 of the customized array view
int cvadv4 = cvNav.vadv4(4,1,2); ////move to 4,1,2 position from the current index data and return a reference
int cvpeek4 = cvNav.vpeek4(3,3); ////get the data at index 3,3 from the current position from the customized view without moving the data access position
...

```

**Navigation using ++ and --**
```C++
....
/////other navigation methods
int nav_ref = wNav++; ////returns a reference to the next data element and increases the data access index
int nav = ++wNav; ////returns the value of the next data element and increases the data access index

int nav_ref1 = wNav--; ////returns a reference to the previous data element and decreases the data access index
int nav1 = --wNav; ////returns the value of the previous data element and decreases the data access index


```
***
# Other Features
## Smart Device Management 
```C++
smartDeviceManager dev;
dev.mapDevice(0);
dev.setDevice();
....
dev.resetDevice();
```

## Smart Event Timings
```C++
smartEvent stopwatch;
...
		
stopwatch.recStart();
for (int i = 0; i < arraySize; i++)
{
	//// printf("index %d: %d + %d = %d\n", i, wHa[i],wHb[i], wHc[i]);
	if (wHc(i) < 0)
	{
		wHc(i) = wHa(i) + wHb(i);
	}
}
stopwatch.recStop();
stopwatch.elapsedTime();
stopwatch.printElapsedTime();


```

## Array Initializations
```C++

const unsigned int arraySize = 10000000;
int* h_a = smartArray<int,smartHost>(arraySize);
int* hp_a = smartArray<int,smartPinnedHost>(arraySize);
int* h_b = smartArray<int,smartHost>(arraySize);
int* h_c = smartArray<int,smartHost>(arraySize);

....
smartSequence<int>(h_a,arraySize,0,1);
smartSequence<int>(h_b,arraySize,0,1);
smartFill<int>(h_c,arraySize,0);
smartSequence<int>(hp_a,arraySize,0);
...
smartFillAsync<int>(d_c,arraySize,-100); ////device arrays
```

## Smart Kernel Configuration (Beta)
```C++
const unsigned int arraySize = 10000000;
....
smartConfig config(arraySize);
addKernel<<<config.getBlockSize(), config.getThreadSize()>>>(wDc.inner_ptr(), wDa.inner_ptr(), wDb.inner_ptr(), arraySize);

```

## Smart Random Numbers and Transformations
* New Kernel function ``` appy_func_core```, perform parallel element wise operations on allocated device arrays
```C++ 
template <typename T, class Op> __global__  
void appy_func_core(T* dev_Array, const smartSize size, Op fn);

template <typename T, class Op> __global__
 void appy_func_core(T* dest, T* src, const smartSize size, Op fn);

template <typename T, class Op> __global__
 void appy_func_core(T* dest, T* src1, T* src2, const smartSize size, Op fn);

``` 

* New Kernel function ``` transform_core```, perform parallel element wise transformations on allocated device arrays. Supports up to 10 allocated device arrays
```C++
template <typename T, class Op> __global__
 void transfrom_core(T* arr, const smartSize size, Op fn );

template <typename T, class Op> __global__
 void transfrom_core(T* arr, T* arr1, T* arr2, const smartSize size, Op fn );

...

template <typename T, class Op> __global__
 void transfrom_core(T* arr, T* arr1, T* arr2, T* arr3, T* arr4,  T* arr5,  T* arr6, T* arr7, T* arr8, T* arr9, const smartSize size, Op fn );

...

``` 

* New Kernel function ``` transform_core_t```, perform parallel element wise transformations on allocated device arrays of different types. Supports up to 10 allocated device arrays and types
```C++ 
template <typename T, class Op> __global__
 void transfrom_core_t(T* arr, const smartSize size, Op fn );


template <typename T, typename T1, typename T2, class Op> __global__
 void transfrom_core_t(T* arr, T1* arr1, T2* arr2, const smartSize size, Op fn );

...

template <typename T, typename T1, typename T2,  typename T3, typename T4, typename T5, typename T6, typename T7, typename T8, typename T9, class Op> __global__
 void transfrom_core_t(T* arr, T1* arr1, T2* arr2, T3* arr3, T4* arr4,  T5* arr5,  T6* arr6, T7* arr7, T8* arr8, T9* arr9, const smartSize size, Op fn );

...

``` 

* Simple Reduction function and function operators for reductions on gpu. Customer implementation of smartOperator can be used with for the reduction kernel.

```C++ 
////pre-defined operators
template <typename T> class smartOperator;
template <typename T> class smartPlus: public smartOperator<T>;
template <typename T> class smartMultiply: public smartOperator<T>;
template <typename T> class smartMax: public smartOperator<T>;
template <typename T> class smartMin: public smartOperator<T>;
template <typename T> class smartOR: public smartOperator<T>;
template <typename T> class smartAND: public smartOperator<T>;

////kernel launcher
template<typename T, class Op>
void smartReduce_kl(T *answer, T *partial, const T *in, size_t N, int numBlocks, int numThreads, Op fn );


``` 

* Block reductions for sums and products of device arrays
```C++ 
smartBlockReduceSUM(d_data, d_result, arraySize); ////d_result is a device array with 1 element
smartBlockReduceMUL(d_data, d_result, arraySize);
releaseSmartReduceParams(d_data); ////frees the buffer used by smartBlockReduceSUM for this type
releaseSmartReduceParamsM(d_data); ////same for smartBlockReduceMUL
```

* Smart Random library for random number generation in on device kernels. Use of a default random number that can be called from any part of the code. Smart Random library provides a lightweight wrapper on cuRand library.

Functions:
```C++ 
 __device__ curandState *defaultStates;
...
__host__ cudaError_t initDefaultRand(int size = 64 * 64, int seed = time(NULL));
__host__ cudaError_t releaseDefaultRand();

``` 

Usage:
```C++ 
initDefaultRand(256*256);
....
////use defaultStates in cuRand calls
....

////MRG32k3a generator
initDefaultRand_MRG32k();
smartRandu(d_a, arraySize, defaultMRG32kstate);
releaseDefaultRand_MRG32k();

releaseDefaultRand(); //// called when done using defaultStates to release memory allocated;

``` 


`smartRandu` gives values between 0 and 1. `smartRandr` gives values between `min` and `max`; for integer types `min` is included and `max` is not, so `smartRandr(d_a, 1, 7, size)` rolls a die. Call `initDefaultRand` once, at the start of the program. The states are kept for the whole session and shared by all source files, so every call continues the same random sequence. Calling it again changes nothing, except that a source file whose own kernels use `defaultStates` must call it once to get access to the shared states. If you pass your own states, provide at least 4096.

* Other Smart Random library functions and kernels
```C++ 
__global__ void setup_rand_kernel(curandState *state, unsigned int size, unsigned int seed);

template <typename T>
__global__ void generate_uniform_kernel(T* result, smartSize size, curandState *state );

template <typename T>
__global__ void generate_uniform_range_kernel(T* result, T lower, T upper, smartSize size, curandState *state );

template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize size, curandState *state = defaultStates);

template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize sizeX, const smartSize sizeY, curandState *state = defaultStates);

template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize sizeX, const smartSize sizeY, const smartSize sizeZ, curandState *state = defaultStates);

template <typename T> 
__host__ cudaError_t smartRandu(T *dev_Array, const smartSize sizeX, const smartSize sizeY, const smartSize sizeZ, const smartSize sizeW, curandState *state = defaultStates);

template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize size, curandState *state = defaultStates);

template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize sizeX, const smartSize sizeY, curandState *state = defaultStates);

template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize sizeX, const smartSize sizeY, const smartSize sizeZ, curandState *state = defaultStates);

template <typename T> 
__host__ cudaError_t smartRandr(T *dev_Array, T min, T max, const smartSize sizeX, const smartSize sizeY, const smartSize sizeZ, const smartSize sizeW, curandState *state = defaultStates);


``` 

***

***

# Latest News
* Smart CUDA v0.2.1 - fixes, Linux support, CMake build and MIT license. See [CHANGELOG.md](CHANGELOG.md)
* [Smart CUDA v0.2.0 (Initial Release) - 18th January, 2014](https://github.com/markamo/Smart-Cuda/releases/tag/v0.2.0)
* [Smart CUDA v0.1.2 (Initial Release) - 19th December, 2013](https://github.com/markamo/Smart-Cuda/releases/tag/v0.1.2)
* [Smart CUDA v0.1.1 (Initial Release) -17th December, 2013](https://github.com/markamo/Smart-Cuda/releases/tag/v0.1.1)
* [SmartCUDA v 0.0.1(draft-release) - 16th December, 2013](https://github.com/markamo/Smart-Cuda/releases/tag/v0.0.1d)


## v0.3 (in development)
v0.3 is a new core built around one idea: **memory knows who owns it, and data moves with `=`**.

```C++
#include "smartCuda_lib/smartCuda_030.h"

smartCompute add(smartView<const float> a, smartView<const float> b, smartView<float> c)
{
	smartSize i = smartX();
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
	smartLaunch(add, 1000, a, b, c);
	smartBorrow(x) = c; // and back, into the vector
}
```

| | Who frees the memory | v0.2 |
|---|---|---|
| `smartOwn<T>(n)` | the variable, at the end of its scope | `scopeLocal` |
| `smartKeep<T>(n)` | you, later, with `clean()`, `smartClean(pointer)` or `smartCleanAll()` | `scopeGlobal` |
| `smartBorrow(pointer, n)` | someone else | `scopeBorrowed` |

* Memory is on the GPU unless you say otherwise: `smartOwn<T, smartHost>(n)`, `smartOwn<T, smartPinnedHost>(n)`, `smartOwn<T, smartUnified>(n)`, `smartBorrow<smartHost>(pointer, n)`.
* All of them take up to 4 dimensions. `slice(start, count)` borrows a part: elements in 1D, rows in 2D, planes in 3D. A slice or `borrow()` must not be used after the memory is freed.
* **A copy is a snapshot, a borrow is the live state.** `before = now;` keeps this moment. `now.borrow()` always shows the current values.
* `=` always copies data, and the sizes must match. `toVector()` copies everything to the CPU, and `get(i)` one element.
* `smartLaunch(kernel, n, arguments...)` runs a kernel for each `smartX()` below `n`, and chooses the blocks and threads. Use `{nx, ny}`, `{nx, ny, nz}` or `a.shape()` for `smartY()` and `smartZ()`. There can be a few more threads than elements, so kernels must check their position. It runs on the GPU that holds the arrays. `<<<blocks, threads>>>` still works too.
* `smartCompute` starts a kernel, and `smartAnywhere` a function that kernels and normal code can call. They stand for `__global__ void` and `__host__ __device__`, which work too.
* `{ smartOnDevice gpu(1); ... }` uses another GPU until the closing brace.
* Errors are thrown as `smartError`. Call `smartWait()` to wait for kernels and find out if they failed. Index checks in kernels are removed when `NDEBUG` is defined, as in CMake Release builds.

**Is it slower than plain CUDA?** In our [benchmark](benchmarks/speed/README.md), copies and kernels take the same time. Starting a kernel takes about 1 us longer, and a pipeline of 4 stages about 9 us. Define `NDEBUG` for full speed: it removes the index checks.

**Using an AI agent?** Give it [AGENTS.md](AGENTS.md): the whole v0.3 API on one page. In a [small test](benchmarks/agents/README.md), agents that had only read that page got 40 of 40 programs right at the first attempt. So did agents using plain CUDA, with about twice as much code.

### Unified memory
`smartOwn<T, smartUnified>(n)` is one array that the CPU and all GPUs use directly, without `=`. CUDA moves the data to where it is used:
```C++
auto a = smartOwn<float, smartUnified>(640, 480);
a(0, 0) = 1;                       // the CPU writes
smartLaunch(scale, a.shape(), a);  // the GPU uses the same array
smartWait();                       // before the CPU touches it again
printf("%g\n", a(0, 0));
```
`smartFor` and the algorithms wait by themselves, so `smartWait()` is only needed after `smartLaunch`. `smartKeep` and `smartBorrow<smartUnified>(pointer, n)` work too.

| 1024 x 1024 floats, TITAN RTX | GPU memory and `=` | Unified |
|---|---|---|
| Kernels only, the data stays on the GPU | 17.1 us | 16.9 us |
| The CPU writes everything, a kernel runs, the CPU reads everything | 7.6 ms | 14.6 ms |
| A kernel runs, the CPU reads one element | 1.06 ms, or 0.04 ms with `get(i)` | 0.21 ms |

So it is good for a first version, and when the CPU only touches a few elements. If the CPU and the GPU take turns with the whole array, normal GPU memory and `=` are faster.

### Compared with CUDA and Thrust
The same small program, which copies a picture to the GPU, blurs it and copies it back. All four are in [benchmarks/compare](benchmarks/compare) and give the same result:

| | Lines | Characters, without spaces |
|---|---|---|
| Plain CUDA | 30 | 938 |
| Thrust | 27 | 680 |
| Smart CUDA, with a kernel | 16 | 452 |
| Smart CUDA, with `smartFor` | 13 | 279 |

| What you have to do | Plain CUDA | Thrust | Smart CUDA |
|---|---|---|---|
| Free the memory | yourself | automatic | automatic |
| Copy data | pointer, bytes and direction | `=` or `copy` | `=` |
| Choose blocks and threads | yourself | automatic | automatic |
| Find a 2D position | `i + w * j` | `k % w`, `k / w` | `in(i, j)` |
| Find errors | check every call | exceptions | exceptions |
| Use memory of other code | pointer | wrapped pointer | `smartBorrow` |
| See the data live | build it yourself | build it yourself | `window.show(a)` |

This is one small example, written by the authors of Smart CUDA. Thrust has many more algorithms, and plain CUDA gives full control over shared memory, streams and textures. Both have more users, documentation and testing. You can use them together with Smart CUDA.

### A for loop on the GPU
```C++
std::vector<float> a(n), b(n), c(n);
float factor = 2;
smartFor(i, n, a, b, c) { c[i] = a[i] * factor + b[i]; };              // note the ; at the end
smartFor2D(i, j, w, h, in, out) { out(i, j) = in(i, j) * 2; };
```
After the size come the names of the arrays that the loop uses, up to 8. Everything else, such as `factor`, is copied into the loop and cannot be changed there. With nvcc, add `--extended-lambda`. With CMake, this is automatic.

* **GPU arrays** are used directly. **CPU arrays** (`std::vector`, C arrays, `smartHost` memory) are copied to the GPU, and back afterwards unless they are `const`. That happens for every loop, so keep data for several loops on the GPU with `smartOwn`.
* `return` skips to the next step, like `continue`. There is no `break`.
* Use `smartSum` instead of `sum += a[i]`, which does not compile.

**When is it worth it?** Compared with a normal `for` on one core, TITAN RTX, from the [example](examples/loop.cu):

| Loop | `smartFor` with vectors | with data on the GPU |
|---|---|---|
| 1000 elements, `a * 2 + 1` | 350 times **slower** | 26 times **slower** |
| 10 million elements, `a * 2 + 1` | 5 times **slower** | 52 times faster |
| 100 000 elements, a sum of 200 sines | 365 times faster | |

So it pays if there is a lot of work for each element, or if the data stays on the GPU.

**Choosing where it runs:** `smartForOn(place, i, n, ...)` and `smartForOn2D(place, i, j, w, h, ...)`:

| Place | |
|---|---|
| `smartGpu` | on the GPU, like `smartFor` |
| `smartCores` | on all cores of the CPU. With nvcc and without CMake, add `-Xcompiler -fopenmp -lgomp` |
| `smartInOrder` | on one core, step by step, like a normal `for` |
| `smartOrderCheck` | in order, and once more backwards: an error if the results are different |
| `smartGroups(d)` | step `i` may use results of step `i - d` and before: `d` steps at a time. In 2D, `d` rows at a time |
| `smartWave()` | 2D: a step may use the results to the left, above, and above left. One diagonal at a time |

In a program compiled by nvcc, light loops on the CPU are much slower than a normal `for`, because the compiler cannot simplify them. The CPU places are for comparing, checking and heavy loops.

**If steps depend on each other**, a parallel loop gives wrong results without any error. Test a loop with `smartOrderCheck` before you trust it. It finds a dependency such as `a[i] = a[i - 1] + 1`, but only if it matters for the data you test with. Then:

* a running total is `smartScan`, and a sum is `smartSum`
* neighbours from the state before: write to a second array, then `swap`
* needs results from further back, the row above, or the left and upper neighbours: `smartGroups` or `smartWave`. Add `smartOrderCheck` to check these too: `smartGroups(4, smartOrderCheck)`
* anything else: `smartInOrder`

Groups and waves need a kernel for each part, so the parts must be large. A wave over 8000 x 8000 elements was 3.8 times faster than a normal loop on the GPU, but one over 1000 x 1000 was 2.2 times slower. On the CPU, waves were slower at both sizes.

### Without a GPU
The same `.cu` file can be compiled for the CPU, with no CUDA installed. Kernels then run on all cores:
```
g++ -std=c++17 -O3 -march=native -DNDEBUG -fopenmp -IsmartCudaTest/smartCudaTest -x c++ examples/add_v030.cu -o add
```
With CMake, use `smartCudaCpuExecutable(name file.cu)`. Without a CUDA compiler, `cmake -B build` builds the CPU versions of the examples and tests, whose names end with `Cpu`.

* Own, keep, borrow, `=`, `smartLaunch`, atomics, pipelines, windows and everything below mean the same on both.
* `<<<>>>`, `threadIdx`, shared memory and calls to CUDA or Thrust only exist on the GPU. Put them inside `#ifdef SMART_CUDA`. A kernel started with `<<<>>>` must be changed to `smartLaunch`.
* "GPU" memory is normal memory here, but the rules stay the same. One mistake is not noticed: borrowing a CPU pointer as GPU memory.
* All hardware calls are in `smartTarget_cuda.hpp` and `smartTarget_cpu.hpp`. Another kind of accelerator needs one more file like them.

### Algorithms
```C++
#include "smartCuda_lib/smartCuda_algorithms.h"

struct Above { float level; smartAnywhere bool operator()(float v) const { return v > level; } };

double total = smartSum(a);
float low = smartLowest(a), high = smartHighest(a); // NaN is left out
smartSort(a);                                       // smallest first, NaN last
smartScan(a, out);                                  // running total
auto big = smartFilter(a, Above{0.5f});             // the elements for which it is true
```
On the GPU they use Thrust, which comes with CUDA. On the CPU they use all cores. They have their own header because Thrust takes long to compile: about 9 s more for a small program.

### Measuring
```C++
smartBenchmark bench("blur, 1024 x 1024");
bench.add("before", [&] { ... });
bench.add("after", [&] { ... });
bench.run();                         // many rounds, in which they take turns
bench.check(before, after, 1e-5);    // are the results the same?
bench.print();
bench.save("report.csv");            // with the GPU, the versions and the date
```
It shows the median, the range of the middle 80% of the rounds, and how many times faster each version is, or that there is no clear difference. `smartTimer` measures any part of a program, and `smartLabel` names it in NVIDIA Nsight. The [example](examples/benchmark.cu) compares a normal loop with a kernel: `./build/benchmarkExample` on the GPU, and `./build/benchmarkExampleCpu` on all cores.

### Live view
![Heat simulation](docs/heat.png)

`smartWindow` shows data while it is being computed:
```C++
#include "smartCuda_lib/smartCuda_window.h"

smartWindow window(800, 800, "heat");
while (window.isOpen())              // until it is closed, or Escape is pressed
{
	smartLaunch(spread, now.shape(), now, next);
	swap(now, next);                 // exchanges the arrays without copying
	window.show(now, 0, 1);          // black is 0, yellow is 1
}
```
The window lends its graphics memory to CUDA, so data on the GPU that draws the screen never passes through the CPU. Data on the CPU or on another GPU is copied first, and it also works where CUDA cannot share with the display, such as a virtual screen.

* `show(data)` without a range uses the smallest and largest values. `show(data.slice(z, 1))` shows one plane of a 3D array.
* `mouse(i, j)` tells which element is being clicked, and `save` saves the picture.
* Needs GLFW and OpenGL. It is built if GLFW is installed (`sudo apt install libglfw3-dev`). Otherwise `cmake -B build -DSMARTCUDA_WINDOW=ON` downloads it.

Use `save("picture.png")` for PNG. `compare(before, after)` shows two arrays with a divider you can drag, `overlay(data, effect)` shows an effect in color on top of the data, `label("text")` writes on the window, and `pressed(GLFW_KEY_SPACE)` reads the keyboard.

Run the [heat simulation](examples/heat.cu) with `./build/heatExample`, and hold the left mouse button to add heat.

### 3D, contours, axes and labels
![The same 3D data as glow, surface and voxels](docs/volume.png)
```C++
window.showVolume(density, smartSurface, 0.5f); // 3D data: smartGlow, smartSurface or smartVoxels. 0.5 is the level
window.showPoints(points, values, 0.01f);       // float3 or float4. the values choose the colors, and are optional
window.showContours(heights, 10);               // 2D data, with lines between 10 levels
window.axes("x (mm)", "y (mm)", 0, 20, 0, 12);  // names, numbers and a color bar. axes3D(...) for 3D
window.label(50, 40, "peak");                   // text at a position in the data. x, y, z in 3D
window.saveWindow("figure.png");                // with the axes and labels
```
![Waves in a pond, with contours, axes and labels](docs/contours.png)

* Drag to turn a 3D scene, and scroll to zoom. `window.camera` does the same from the program.
* Without a window, also on a computer without a display: `smartSave(smartDrawVolume(density, 800, 600), "a.png")`. `smartDrawPoints` and `smartDrawContours` work the same way, without axes and labels.
* All of it is drawn by normal kernels, so it also works in the CPU version, but slower.
* Points shine through each other, so they do not hide what is behind them.

Run the [volume](examples/volume.cu) and [contours](examples/contours.cu) examples with `./build/volumeExample` and `./build/contoursExample`.

### Tutorials and more examples
New here? The [tutorials](tutorials/README.md) go from the first copy to a complete graphics pipeline, in seven short lessons.

![A stirred fluid, the Mandelbrot set, colliding balls, and vortices behind a cylinder](docs/examples.png)

| Example | Live | Checks itself |
|---|---|---|
| [Fluid](examples/fluid.cu) | `./build/fluidExample`: stir it with the mouse | no cell gains or loses fluid |
| [Mandelbrot](examples/mandelbrot.cu) | `./build/mandelbrotExample`: hold the mouse button to fly in | `benchmark` compares the CPU and the GPU |
| [Particles](examples/particles.cu) | `./build/particlesExample`: 31 944 balls, G tips the box | the grid finds the same collisions as comparing all pairs |
| [Flow, CFD](examples/cfd.cu) | `./build/cfdExample`: draw obstacles with the mouse | `check` compares two cases with published results |

### Seeing an optimization with 17 parameters
![The guessed terrain of two parameters, the same ground in other universes, and all pairs of parameters](docs/universes.png)

Every trial of an optimizer says something about the terrain of the error. With 17 parameters that terrain cannot be drawn, but its slices can. The [universes example](examples/universes.cu) guesses the whole terrain from the trials, with all parameters (kriging), and shows:

* **the terrain** of two parameters, with the others at the best trial. The pin is the best trial.
* **parallel universes**: the same ground, with a third parameter from low to high. If only the height changes, that parameter does not interact with the ground. If the shape changes, it does.
* **all 136 pairs**: small terrains above the diagonal, and how strongly each pair interacts below it. Click one to go there.

`./build/universesExample` runs it live on the Rosenbrock, Griewank and Ackley functions, and T switches to the real terrain. `./build/universesExample trials.csv` shows your own trials: the parameters first and the error last on each line.

`./build/universesExample check` compares it with the real terrains, and with the usual 2D plot: the average of the trials near each place. 1 is perfect. After 5040 trials:

| | Best universe: 2D plot | guess | Other universes: 2D plot | guess | Interacting pairs: 2D plot | guess |
|---|---|---|---|---|---|---|
| Rosenbrock | 0.93 | 0.96 | 0.80 | 0.81 | 9 of 16 | 14 of 16 |
| Griewank | 0.95 | 1.00 | 0.95 | 0.99 | | |
| Ackley | 0.95 | 0.99 | 0.92 | 0.94 | | |

The 2D plot is already good for the general shape. The guess is mostly better at finding which parameters interact. Know its limits:

* It shows the large shapes. The small ripples of Ackley and Griewank are lost: 5000 trials are few in 17 dimensions.
* It does not replace the optimizer. "Ranks unseen trials" in the corner falls to about 0 late in the search, when all new trials are close to the best one and to each other.
* It needs trials that change several parameters at once. An optimizer that changes one at a time says little about interactions, and the example warns about that. Adding random trials helps.

### A larger example: colliding galaxies
![Two galaxies before, during and after they meet](docs/nbody.png)

The [n-body simulation](examples/nbody.cu) uses most of the library: a kernel for the gravity, `smartFor` for the movement, `smartSum` to check the energy, and `window.showPoints` to see it. Every body pulls on every other one. `./build/nbodyExample` shows it live, and `./build/nbodyExample benchmark` compares the same gravity code in three places:

| One step with 8192 bodies, 67 million pulls | Time | |
|---|---|---|
| `for`, one core | 615 ms | |
| `smartForOn(smartCores, ...)`, 24 threads | 61 ms | 10 times faster |
| `smartLaunch`, TITAN RTX | 1.9 ms | 322 times faster |

The computer was also busy with other work, so the times for the CPU could be somewhat better. With 16 384 bodies a step takes 2.8 ms, and after 3000 steps the energy, which should stay the same, had changed by 0.007 %.

### Pipelines
![The input and the edges, with a divider, and the outlines on top of the input](docs/pipeline.png)

A pipeline runs your own functions one after the other. You write the kernels, and it owns the memory in between:
```C++
smartCompute blur(smartView<const float> in, smartView<float> out, int radius);
smartCompute edges(smartView<const float> in, smartView<float> out);

smartPipeline<float> p;
p.add("blur", blur, 3);              // a kernel, and its extra arguments
p.add("edges", edges);

auto result = p.run(picture);        // borrowed, valid until the next run
window.show(p);                      // look inside every stage, live
p.save("snapshots");                 // every layer as a picture, and layers.txt with their values and times
```
* `p.layer("blur")` is the output of a stage, `p.milliseconds(1)` how long it took on the GPU, and `p.enable("blur", false)` switches it off.
* A stage can also be a function with several kernels, or a call to Thrust: `p.add("name", [](const smartMemory<float> &in, smartMemory<float> &out) { ... });`
* Input on the GPU is borrowed, not copied: keep it alive and unchanged while you look at `layer(0)`. A temporary, or `p.run(std::move(picture))`, is taken over by the pipeline.
* All layers have the same type and size as the input. Each stage keeps its own memory, so that every layer can be shown.
* In `window.show(p)`: the arrow keys choose the layer, the mouse moves the divider, space switches to the overlay, D switches the stage off, and S saves a snapshot.
* Without a window: `smartSave(a, "a.png")` saves any 1D or 2D array, and `smartMeasure(a)` gives its smallest, largest and average value.

Run the [example](examples/pipeline.cu) with `./build/pipelineExample`.

### Features under consideration for future releases
- [-] Live visualization of GPU data (heatmaps, contours, 3D points and volumes done; line plots to do)
- [-] Managed memory (`smartUnified` in v0.3)
- [-] Smart Kernel
- [-] Smart Device
- [-] SmartArrayWrapper.apply_func()
- [ ] SmartArrayWrapper.apply_funcAsync()
- [-] SmartArrayWrapper.sort() (`smartSort` in v0.3)
- [ ] SmartArrayWrapper.sortAsync()
- [-] SmartArrayWrapper.reduce() (`smartSum`, `smartLowest` and `smartHighest` in v0.3)
- [-] SmartArrayWrapper.scan() (`smartScan` in v0.3)
- [ ] Smart Array Wrapper basic mathematical operators
- [-] Full integration with STL::array and STL::vector
- [-] Full integration with Thrust::host_vector and Thrust::device_vector
- [-] Basic integration with OpenCL, OpenMP, TBB, and C++ AMP (v0.3 runs on the CPU with OpenMP; AMD and others to do) 
- [ ] Integration with other CUDA libraries 
- [-] Multi-Host and Multi-Device data allocation and management
- [ ] Etc.

### Authors and Contributors
The original creator of Smart CUDA is Mark Amo-Boateng (@markamo). 

### License
MIT, see [LICENSE](LICENSE).

### Support or Contact
Having trouble with Smart CUDA? Check out this [Wiki] (https://github.com/markamo/Smart-Cuda/wiki). Visit http://markamo.github.io/Smart-Cuda/ or https://github.com/markamo/Smart-Cuda for latest news and source codes. Feel free to contact smartcuda@outlook.com for additional support.
