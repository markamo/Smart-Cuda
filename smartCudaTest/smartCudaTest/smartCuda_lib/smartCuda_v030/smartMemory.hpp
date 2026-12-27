/*
 *  SMART CUDA 0.3.0: memory that knows who owns it
 *
 *  smartOwn     the memory is freed automatically at the end of the scope
 *  smartKeep    the memory lives on until you clean it
 *  smartBorrow  the memory belongs to someone else and is never freed
 *  =            copies data, in any direction. it never changes who owns what
 *
 *  Needs C++17. Errors are thrown as smartError.
 */

#pragma once

#include <cuda_runtime.h>
#include <atomic>
#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <type_traits>
#include <vector>

// memory locations, the same as in v0.2
#ifndef smartHost
#define smartHost 0
#define smartDevice 1
#define smartPinnedHost 2
#endif

// sizes and positions: signed 64-bit
typedef long long smartSize;

// how many times to run a kernel in each direction: n, {nx, ny} or {nx, ny, nz}
struct smartShape
{
	smartSize x, y, z;
	smartShape(smartSize _x, smartSize _y = 1, smartSize _z = 1) : x(_x), y(_y), z(_z) {}
};

class smartError : public std::exception
{
	char message[512];
public:
	explicit smartError(const char *text) { snprintf(message, sizeof(message), "Smart CUDA: %s", text); }
	const char *what() const noexcept override { return message; }
};

// throws a smartError, with the message written like printf
[[noreturn]] inline void smartFail(const char *format, ...)
{
	char text[480];
	va_list values;
	va_start(values, format);
	vsnprintf(text, sizeof(text), format, values);
	va_end(values);
	throw smartError(text);
}

////////////////////////////////////////////////////////////////////////////////
// devices

// throws if a CUDA call failed. the description is written like printf
inline void smartCheck(cudaError_t status, const char *format, ...)
{
	if (status == cudaSuccess) return;
	cudaGetLastError(); // reported here, so it must not show up again in a later, unrelated call
	char doing[300];
	va_list values;
	va_start(values, format);
	vsnprintf(doing, sizeof(doing), format, values);
	va_end(values);
	smartFail("%s failed: %s", doing, cudaGetErrorString(status));
}

inline int smartDeviceCount()
{
	int count = 0;
	return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

inline int smartCurrentDevice()
{
	int device = 0;
	smartCheck(cudaGetDevice(&device), "reading the current device");
	return device;
}

// waits for all work on the current device, and reports kernels that failed or could not start
inline void smartWait()
{
	smartCheck(cudaDeviceSynchronize(), "work on the GPU");
	smartCheck(cudaGetLastError(), "starting work on the GPU");
}

// uses a device until the end of the scope, then goes back to the previous one:
//     { smartOnDevice gpu(1); auto a = smartOwn<float>(n); }
class smartOnDevice
{
	int previous;
public:
	explicit smartOnDevice(int device) : previous(smartCurrentDevice())
	{
		smartCheck(cudaSetDevice(device), "selecting device %d of %d", device, smartDeviceCount());
	}
	~smartOnDevice() { cudaSetDevice(previous); }
	smartOnDevice(const smartOnDevice &) = delete;
	smartOnDevice &operator=(const smartOnDevice &) = delete;
};

////////////////////////////////////////////////////////////////////////////////
// smartView: what a kernel receives. a pointer with its dimensions, which owns nothing.
// indexes are checked in debug builds. define NDEBUG (CMake Release) to remove the checks.

template <typename T, int location = smartDevice>
class smartView
{
	T *ptr;
	smartSize nx, ny, nz, nw;
public:
	__host__ __device__ smartView(T *_ptr, smartSize x, smartSize y = 1, smartSize z = 1, smartSize w = 1)
		: ptr(_ptr), nx(x), ny(y), nz(z), nw(w) {}

	__host__ __device__ smartSize size() const { return nx * ny * nz * nw; }
	__host__ __device__ smartSize sizeX() const { return nx; }
	__host__ __device__ smartSize sizeY() const { return ny; }
	__host__ __device__ smartSize sizeZ() const { return nz; }
	__host__ __device__ smartSize sizeW() const { return nw; }
	__host__ __device__ T *data() const { return ptr; }

	// position in memory order
	__host__ __device__ T &operator[](smartSize i) const
	{
		assert(i >= 0 && i < size() && "Smart CUDA: index outside the array");
		return ptr[i];
	}
	__host__ __device__ T &operator()(smartSize i) const { return (*this)[i]; }
	__host__ __device__ T &operator()(smartSize i, smartSize j, smartSize k = 0, smartSize w = 0) const
	{
		assert(i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz && w >= 0 && w < nw && "Smart CUDA: index outside the array");
		return ptr[i + nx * (j + ny * (k + nz * w))];
	}
};

////////////////////////////////////////////////////////////////////////////////
// allocation, and the list of kept memory

namespace smartDetail
{
	enum Owner { owned, kept, borrowed };

	inline const char *name(int location)
	{
		return location == smartHost ? "host" : location == smartDevice ? "device" : "pinned host";
	}

	inline cudaError_t release(void *ptr, int location)
	{
		if (location == smartDevice) return cudaFree(ptr);
		if (location == smartPinnedHost) return cudaFreeHost(ptr);
		free(ptr);
		return cudaSuccess;
	}

	// zeroed memory
	inline void *allocate(size_t bytes, int location)
	{
		void *ptr = NULL;
		cudaError_t status = cudaSuccess;
		if (location == smartDevice) status = cudaMalloc(&ptr, bytes);
		else if (location == smartPinnedHost) status = cudaMallocHost(&ptr, bytes);
		else ptr = calloc(bytes, 1);

		if (status == cudaSuccess && ptr == NULL) status = cudaErrorMemoryAllocation;
		smartCheck(status, "allocating %zu bytes of %s memory", bytes, name(location));

		if (location == smartPinnedHost) memset(ptr, 0, bytes);
		if (location == smartDevice && (status = cudaMemset(ptr, 0, bytes)) != cudaSuccess)
		{
			cudaFree(ptr);
			smartCheck(status, "clearing new device memory");
		}
		return ptr;
	}

	// memory from smartKeep that has not been cleaned yet. reports what is left when the program ends.
	// a plain list, because <map> and <mutex> would add a second to every compilation
	class KeptList
	{
		struct Kept { void *ptr; size_t bytes; int location; const char *file; int line; Kept *next; };
		Kept *first = NULL;
		std::atomic_flag busy = ATOMIC_FLAG_INIT;
		struct Lock
		{
			std::atomic_flag &flag;
			explicit Lock(std::atomic_flag &f) : flag(f) { while (flag.test_and_set(std::memory_order_acquire)) {} }
			~Lock() { flag.clear(std::memory_order_release); }
		};
		// takes one out of the list. NULL means any
		Kept *remove(const void *ptr)
		{
			Lock lock(busy);
			for (Kept **p = &first; *p != NULL; p = &(*p)->next)
				if (ptr == NULL || (*p)->ptr == ptr) { Kept *found = *p; *p = found->next; return found; }
			return NULL;
		}
		static void free(Kept *kept)
		{
			cudaError_t status = release(kept->ptr, kept->location);
			delete kept;
			smartCheck(status, "cleaning kept memory");
		}
	public:
		void add(void *ptr, size_t bytes, int location, const char *file, int line)
		{
			Kept *kept = new Kept{ptr, bytes, location, file, line, NULL};
			Lock lock(busy);
			kept->next = first;
			first = kept;
		}
		void clean(const void *ptr)
		{
			Kept *kept = ptr == NULL ? NULL : remove(ptr);
			if (kept == NULL) smartFail("this memory was already cleaned, or was not made by smartKeep");
			free(kept);
		}
		void cleanAll() { while (Kept *kept = remove(NULL)) free(kept); }
		size_t count()
		{
			Lock lock(busy);
			size_t n = 0;
			for (Kept *p = first; p != NULL; p = p->next) n++;
			return n;
		}
		~KeptList()
		{
			for (Kept *p = first; p != NULL; p = p->next)
				fprintf(stderr, "Smart CUDA: %zu bytes of %s memory kept at %s:%d were never cleaned\n", p->bytes, name(p->location), p->file, p->line);
		}
	};
	inline KeptList &keptList() { static KeptList list; return list; }

	// catches a CPU pointer borrowed as GPU memory, or the other way round
	inline void checkLocation(const void *ptr, int location)
	{
		cudaPointerAttributes info;
		if (cudaPointerGetAttributes(&info, ptr) != cudaSuccess) { cudaGetLastError(); return; }
		if (location == smartDevice && info.type == cudaMemoryTypeUnregistered)
			throw smartError("this is a normal CPU pointer, which the GPU cannot use. borrow it with smartBorrow<smartHost>");
		if (location != smartDevice && info.type == cudaMemoryTypeDevice)
			throw smartError("this is a GPU pointer, which the CPU cannot use. borrow it with smartBorrow<smartDevice>");
	}
}

////////////////////////////////////////////////////////////////////////////////
// smartMemory: made with smartOwn, smartKeep or smartBorrow

template <typename T, int location = smartDevice>
class smartMemory
{
	typedef typename std::remove_const<T>::type Value;
	static_assert(std::is_trivially_copyable<Value>::value, "Smart CUDA: the elements must be plain data that can be copied byte by byte");
	static_assert(location == smartHost || location == smartDevice || location == smartPinnedHost, "Smart CUDA: unknown memory location");

	T *ptr = NULL;
	smartSize n[4] = {0, 1, 1, 1};
	smartDetail::Owner owner = smartDetail::owned;
	int gpu = 0;

	template <typename U, int L> friend class smartMemory;

	void copyFrom(const Value *source, smartSize count)
	{
		static_assert(!std::is_const<T>::value, "Smart CUDA: this memory is read-only");
		if (ptr == NULL && size() == 0 && owner == smartDetail::owned && count > 0)
		{
			smartMemory fresh(smartDetail::owned, count, 1, 1, 1, NULL, 0, true);
			take(fresh);
		}
		if (count != size())
			smartFail("cannot copy %lld elements into %lld. use slice() to copy a part", count, size());
		if (count == 0 || source == ptr) return;
		if (source < ptr + count && ptr < source + count) throw smartError("cannot copy between overlapping parts of the same memory");
		smartCheck(cudaMemcpy(ptr, source, count * sizeof(T), cudaMemcpyDefault), "copying data");
	}

public:
	// empty. the first = allocates it, as an owner
	smartMemory() {}

	// used by smartOwn, smartKeep and smartBorrow
	smartMemory(smartDetail::Owner _owner, smartSize x, smartSize y, smartSize z, smartSize w, const char *file, int line, bool)
		: n{x, y, z, w}, owner(_owner)
	{
		if (x < 0 || y < 0 || z < 0 || w < 0) throw smartError("sizes cannot be negative");
		if (location == smartDevice) gpu = smartCurrentDevice();
		if (size() == 0) return;
		ptr = (T *)smartDetail::allocate(size() * sizeof(T), location);
		if (owner == smartDetail::kept) smartDetail::keptList().add(const_cast<Value *>(ptr), size() * sizeof(T), location, file, line);
	}
	smartMemory(T *_ptr, smartSize x, smartSize y, smartSize z, smartSize w, int device)
		: ptr(_ptr), n{x, y, z, w}, owner(smartDetail::borrowed), gpu(device) {}

	// memory cannot be copied by accident: use a = b to copy the data, or borrow() to share it
	smartMemory(const smartMemory &) = delete;

	smartMemory(smartMemory &&other) noexcept { take(other); }

	~smartMemory()
	{
		if (owner == smartDetail::owned && ptr != NULL) smartDetail::release(const_cast<Value *>(ptr), location);
	}

	// = copies the data. the sizes must match
	smartMemory &operator=(const smartMemory &other)
	{
		copyShape(other);
		copyFrom(other.ptr, other.size());
		return *this;
	}
	template <typename U, int from>
	smartMemory &operator=(const smartMemory<U, from> &other)
	{
		static_assert(std::is_same<typename std::remove_const<U>::type, Value>::value, "Smart CUDA: = needs the same element type on both sides");
		copyShape(other);
		copyFrom(other.ptr, other.size());
		return *this;
	}
	smartMemory &operator=(const std::vector<Value> &other) { copyFrom(other.data(), (smartSize)other.size()); return *this; }
	smartMemory &operator=(std::initializer_list<Value> other) { copyFrom(other.begin(), (smartSize)other.size()); return *this; }
	template <size_t count>
	smartMemory &operator=(const Value (&other)[count]) { copyFrom(other, (smartSize)count); return *this; }

	// exchanges two arrays without copying, for example the old and new state of a simulation.
	// write swap(a, b), not std::swap(a, b), which copies the data
	friend void swap(smartMemory &a, smartMemory &b) noexcept
	{
		smartMemory old(std::move(a));
		a.take(b);
		b.take(old);
	}

	std::vector<Value> toVector() const
	{
		std::vector<Value> result((size_t)size());
		if (size() > 0) smartCheck(cudaMemcpy(result.data(), ptr, size() * sizeof(T), cudaMemcpyDefault), "copying data");
		return result;
	}

	// one element, from anywhere. slow for GPU memory: meant for checking results
	Value get(smartSize i, smartSize j = 0, smartSize k = 0, smartSize w = 0) const
	{
		Value value;
		smartCheck(cudaMemcpy(&value, ptr + position(i, j, k, w), sizeof(T), cudaMemcpyDefault), "copying data");
		return value;
	}

	// direct access, for CPU memory
	T &operator()(smartSize i, smartSize j = 0, smartSize k = 0, smartSize w = 0) const
	{
		static_assert(location != smartDevice, "Smart CUDA: the CPU cannot access GPU memory directly. use get(i), or copy it with =");
		return ptr[position(i, j, k, w)];
	}

	smartSize size() const { return n[0] * n[1] * n[2] * n[3]; }
	smartSize sizeX() const { return n[0]; }
	smartSize sizeY() const { return n[1]; }
	smartSize sizeZ() const { return n[2]; }
	smartSize sizeW() const { return n[3]; }
	smartShape shape() const // for smartLaunch
	{
		if (n[3] > 1) throw smartError("a kernel has at most 3 directions. use size(), or a slice() of this 4D array");
		return smartShape(n[0], n[1], n[2]);
	}
	T *data() const { return ptr; }
	bool owns() const { return owner == smartDetail::owned && ptr != NULL; } // true if this variable frees the memory
	int device() const { return gpu; } // the device that holds GPU memory

	// the same memory, borrowed
	smartMemory borrow() const { return smartMemory(ptr, n[0], n[1], n[2], n[3], gpu); }

	// part of the memory, borrowed: elements of a 1D array, rows in 2D, planes in 3D, volumes in 4D
	smartMemory slice(smartSize start, smartSize count) const
	{
		int d = n[3] > 1 ? 3 : n[2] > 1 ? 2 : n[1] > 1 ? 1 : 0;
		if (start < 0 || count < 0 || start > n[d] || count > n[d] - start)
			smartFail("slice of %lld from %lld is outside the size %lld", count, start, n[d]);
		smartSize m[4] = {n[0], n[1], n[2], n[3]}, step = 1;
		for (int i = 0; i < d; i++) step *= n[i];
		m[d] = count;
		return smartMemory(ptr + start * step, m[0], m[1], m[2], m[3], gpu);
	}

	// lets go of the memory now: frees it if owned or kept, leaves it alone if borrowed
	void clean()
	{
		smartMemory old(std::move(*this));
		if (old.ptr == NULL || old.owner == smartDetail::borrowed) return;
		Value *p = const_cast<Value *>(old.ptr);
		old.ptr = NULL;
		if (old.owner == smartDetail::kept) smartDetail::keptList().clean(p);
		else smartCheck(smartDetail::release(p, location), "cleaning memory");
	}

	// for kernels: smartMemory converts to a smartView parameter by itself.
	// pinned host memory can also be used in kernels, normal host memory cannot
	smartView<T, location> view() const { return smartView<T, location>(ptr, n[0], n[1], n[2], n[3]); }

	template <typename U, int to, typename = typename std::enable_if<
		(std::is_same<U, T>::value || std::is_same<U, const T>::value) &&
		(to == location || (to == smartDevice && location == smartPinnedHost))>::type>
	operator smartView<U, to>() const { return smartView<U, to>(ptr, n[0], n[1], n[2], n[3]); }

private:
	void take(smartMemory &other)
	{
		ptr = other.ptr; owner = other.owner; gpu = other.gpu;
		for (int i = 0; i < 4; i++) n[i] = other.n[i];
		other.ptr = NULL; other.owner = smartDetail::owned;
		other.n[0] = 0; other.n[1] = other.n[2] = other.n[3] = 1;
	}

	// an empty destination gets the dimensions of the source
	template <typename U, int from>
	void copyShape(const smartMemory<U, from> &other)
	{
		if (ptr != NULL || size() != 0 || owner != smartDetail::owned || other.ptr == NULL) return;
		smartMemory fresh(smartDetail::owned, other.n[0], other.n[1], other.n[2], other.n[3], NULL, 0, true);
		take(fresh);
	}

	smartSize position(smartSize i, smartSize j, smartSize k, smartSize w) const
	{
		// with one index, it is the position in memory order
		bool inside = (j == 0 && k == 0 && w == 0) ? (i >= 0 && i < size())
			: (i >= 0 && i < n[0] && j >= 0 && j < n[1] && k >= 0 && k < n[2] && w >= 0 && w < n[3]);
		if (!inside)
			smartFail("index (%lld, %lld, %lld, %lld) is outside the array", i, j, k, w);
		return i + n[0] * (j + n[1] * (k + n[2] * w));
	}
};

////////////////////////////////////////////////////////////////////////////////
// own, keep, borrow

// freed automatically at the end of the scope
template <typename T, int location = smartDevice>
[[nodiscard]] smartMemory<T, location> smartOwn(smartSize x, smartSize y = 1, smartSize z = 1, smartSize w = 1)
{
	return smartMemory<T, location>(smartDetail::owned, x, y, z, w, NULL, 0, true);
}

// lives on until clean(), smartClean(pointer) or smartCleanAll(). if it never is, the program says so when it ends
template <typename T, int location = smartDevice>
[[nodiscard]] smartMemory<T, location> smartKeep(smartSize x, smartSize y = 1, smartSize z = 1, smartSize w = 1,
	const char *file = __builtin_FILE(), int line = __builtin_LINE())
{
	return smartMemory<T, location>(smartDetail::kept, x, y, z, w, file, line, true);
}

// uses memory that belongs to someone else, and never frees it
template <int location = smartDevice, typename T>
[[nodiscard]] smartMemory<T, location> smartBorrow(T *ptr, smartSize x, smartSize y = 1, smartSize z = 1, smartSize w = 1)
{
	if (x < 0 || y < 0 || z < 0 || w < 0) throw smartError("sizes cannot be negative");
	if (ptr == NULL && x * y * z * w > 0) throw smartError("cannot borrow a NULL pointer");
	int device = 0;
	if (ptr != NULL)
	{
		smartDetail::checkLocation(ptr, location);
		cudaPointerAttributes info;
		if (location == smartDevice && cudaPointerGetAttributes(&info, ptr) == cudaSuccess) device = info.device;
	}
	return smartMemory<T, location>(ptr, x, y, z, w, device);
}
template <typename T>
[[nodiscard]] smartMemory<T, smartHost> smartBorrow(std::vector<T> &v) { return smartMemory<T, smartHost>(v.data(), (smartSize)v.size(), 1, 1, 1, 0); }
template <typename T>
[[nodiscard]] smartMemory<const T, smartHost> smartBorrow(const std::vector<T> &v) { return smartMemory<const T, smartHost>(v.data(), (smartSize)v.size(), 1, 1, 1, 0); }

// cleans memory from smartKeep, by its pointer or all of it
template <typename T> void smartClean(T *ptr) { smartDetail::keptList().clean((void *)ptr); }
inline void smartCleanAll() { smartDetail::keptList().cleanAll(); }
inline size_t smartKeptCount() { return smartDetail::keptList().count(); }
