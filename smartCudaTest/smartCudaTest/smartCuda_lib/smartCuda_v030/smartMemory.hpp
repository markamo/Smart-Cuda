/*
 *  SMART CUDA 0.3.5: memory that knows who owns it
 *
 *  smartOwn     the memory is freed automatically at the end of the scope
 *  smartKeep    the memory lives on until you clean it
 *  smartBorrow  the memory belongs to someone else and is never freed
 *  =            copies data, in any direction. it never changes who owns what
 *
 *  auto x = a.borrow();  the same memory, live
 *  auto x = a.peek();    the same memory, live but read-only
 *  auto x = a.copy();    new memory, a snapshot
 *
 *  Needs C++17. Errors are thrown as smartError.
 */

#pragma once

#include "smartTarget.hpp"
#include <atomic>
#include <initializer_list>
#include <utility>
#include <vector>

SMART_BEGIN

////////////////////////////////////////////////////////////////////////////////
// devices

inline int smartDeviceCount() { return smartDetail::countDevices(); }
inline int smartCurrentDevice() { return smartDetail::currentDevice(); }

// waits for all work on the current device, and reports kernels that failed or could not start
inline void smartWait() { smartDetail::waitForDevice(); }

// uses a device until the end of the scope, then goes back to the previous one:
//     { smartOnDevice gpu(1); auto a = smartOwn<float>(n); }
class smartOnDevice
{
	int previous;
public:
	explicit smartOnDevice(int device) : previous(smartCurrentDevice()) { smartDetail::useDevice(device); }
	~smartOnDevice() { smartDetail::returnToDevice(previous); }
	smartOnDevice(const smartOnDevice &) = delete;
	smartOnDevice &operator=(const smartOnDevice &) = delete;
};

////////////////////////////////////////////////////////////////////////////////
// smartView: what a kernel receives. a pointer with its dimensions, which owns nothing.
//     smartView<float> in                 to read
//     smartView<float, smartWrite> out    to read and write
// both are the memory of the array, not a copy.
// indexes are checked in debug builds. define NDEBUG (CMake Release) to remove the checks.

enum smartAccess { smartRead, smartWrite };

template <typename T, smartAccess access = smartRead, int location = smartDevice>
class smartView
{
	static_assert(access == smartRead, "Smart CUDA: use smartView<T>, or smartView<T, smartWrite> to write");
	const T *ptr;
	smartSize nx, ny, nz, nw;
public:
	smartAnywhere smartView(const T *_ptr, smartSize x, smartSize y = 1, smartSize z = 1, smartSize w = 1)
		: ptr(_ptr), nx(x), ny(y), nz(z), nw(w) {}

	smartAnywhere smartSize size() const { return nx * ny * nz * nw; }
	smartAnywhere smartSize sizeX() const { return nx; }
	smartAnywhere smartSize sizeY() const { return ny; }
	smartAnywhere smartSize sizeZ() const { return nz; }
	smartAnywhere smartSize sizeW() const { return nw; }
	smartAnywhere const T *data() const { return ptr; }

	// position in memory order
	smartAnywhere const T &operator[](smartSize i) const
	{
		assert(i >= 0 && i < size() && "Smart CUDA: index outside the array");
		return ptr[i];
	}
	smartAnywhere const T &operator()(smartSize i) const { return (*this)[i]; }
	smartAnywhere const T &operator()(smartSize i, smartSize j, smartSize k = 0, smartSize w = 0) const
	{
		assert(i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz && w >= 0 && w < nw && "Smart CUDA: index outside the array");
		return ptr[i + nx * (j + ny * (k + nz * w))];
	}
};

// to read and write. it is also a smartView<T>, so functions that only read take both.
// it is only made from memory that can be changed, so removing the const is safe
template <typename T, int location>
class smartView<T, smartWrite, location> : public smartView<T, smartRead, location>
{
	static_assert(!std::is_const<T>::value, "Smart CUDA: a const type cannot be written. use smartView<T> to read, or smartView<T, smartWrite>");
	typedef smartView<T, smartRead, location> Reader;
public:
	smartAnywhere smartView(T *_ptr, smartSize x, smartSize y = 1, smartSize z = 1, smartSize w = 1) : Reader(_ptr, x, y, z, w) {}
	smartAnywhere T *data() const { return const_cast<T *>(Reader::data()); }
	smartAnywhere T &operator[](smartSize i) const { return const_cast<T &>(Reader::operator[](i)); }
	smartAnywhere T &operator()(smartSize i) const { return const_cast<T &>(Reader::operator[](i)); }
	smartAnywhere T &operator()(smartSize i, smartSize j, smartSize k = 0, smartSize w = 0) const { return const_cast<T &>(Reader::operator()(i, j, k, w)); }
};

// smartView<const T> is the same as smartView<T>
template <typename T, int location>
class smartView<const T, smartRead, location> : public smartView<T, smartRead, location>
{
public:
	smartAnywhere smartView(const T *_ptr, smartSize x, smartSize y = 1, smartSize z = 1, smartSize w = 1) : smartView<T, smartRead, location>(_ptr, x, y, z, w) {}
	smartAnywhere smartView(const smartView<T, smartRead, location> &other) : smartView<T, smartRead, location>(other) {}
};

namespace smartDetail
{
	// the view of an array: to read if its type is const, else to read and write
	template <typename T, int location = smartDevice>
	using ViewFor = smartView<typename std::remove_const<T>::type, std::is_const<T>::value ? smartRead : smartWrite, location>;
}

////////////////////////////////////////////////////////////////////////////////
// the list of kept memory

namespace smartDetail
{
	enum Owner { owned, kept, borrowed };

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
			const char *problem = release(kept->ptr, kept->location);
			delete kept;
			if (problem != NULL) smartFail("cleaning kept memory failed: %s", problem);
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

	// catches a CPU pointer borrowed as GPU memory, or the other way round. returns the device
	inline int checkLocation(const void *ptr, int location)
	{
		int device = 0;
		PointerKind kind = kindOf(ptr, device);
		if (location == smartDevice && kind == cpuPointer)
			throw smartError("this is a normal CPU pointer, which the GPU cannot use. borrow it with smartBorrow<smartHost>");
		if ((location == smartHost || location == smartPinnedHost) && kind == gpuPointer)
			throw smartError("this is a GPU pointer, which the CPU cannot use. borrow it with smartBorrow<smartDevice>");
		if (location == smartUnified && kind != otherPointer)
			throw smartError("this is not unified memory. borrow it with smartBorrow<smartHost> or smartBorrow<smartDevice>");
		return location == smartDevice || location == smartUnified ? device : 0;
	}
}

////////////////////////////////////////////////////////////////////////////////
// smartMemory: made with smartOwn, smartKeep or smartBorrow

template <typename T, int location> class smartMemory;
namespace smartDetail { template <typename T, int location> void print(const smartMemory<T, location> &a, const char *name); } // see smartImage.hpp
template <typename Part, int places> class smartExpression; // a + b, see smartExpressions.hpp

template <typename T, int location = smartDevice>
class smartMemory
{
	typedef typename std::remove_const<T>::type Value;
	static_assert(std::is_trivially_copyable<Value>::value, "Smart CUDA: the elements must be plain data that can be copied byte by byte");
	static_assert(location == smartHost || location == smartDevice || location == smartPinnedHost || location == smartUnified, "Smart CUDA: unknown memory location");

	T *ptr = NULL;
	smartSize n[4] = {0, 1, 1, 1};
	smartDetail::Owner owner = smartDetail::owned;
	int gpu = 0;

	template <typename U, int L> friend class smartMemory;

	// pinned and unified memory: another GPU can still write it, and a copy only waits for the current one
	static constexpr bool shares = location == smartPinnedHost || location == smartUnified;

	void copyFrom(const Value *source, smartSize count, bool sourceShares = false)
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
		if (shares || sourceShares) smartDetail::waitForOtherDevices();
		smartDetail::copyBytes(ptr, source, count * sizeof(T));
	}

public:
	// empty. the first = allocates it, as an owner
	smartMemory() {}

	// used by smartOwn, smartKeep and smartBorrow
	smartMemory(smartDetail::Owner _owner, smartSize x, smartSize y, smartSize z, smartSize w, const char *file, int line, bool)
		: n{x, y, z, w}, owner(_owner)
	{
		if (x < 0 || y < 0 || z < 0 || w < 0) throw smartError("sizes cannot be negative");
		if (location == smartDevice || location == smartUnified) gpu = smartCurrentDevice();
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
		copyFrom(other.ptr, other.size(), smartMemory<U, from>::shares);
		return *this;
	}
	smartMemory &operator=(const std::vector<Value> &other) { copyFrom(other.data(), (smartSize)other.size()); return *this; }
	smartMemory &operator=(std::initializer_list<Value> other) { copyFrom(other.begin(), (smartSize)other.size()); return *this; }
	template <size_t count>
	smartMemory &operator=(const Value (&other)[count]) { copyFrom(other, (smartSize)count); return *this; }

	// = runs the operators: c = a + 2 * b. see smartExpressions.hpp
	template <typename Part, int places>
	smartMemory(smartExpression<Part, places> &&e) { *this = std::move(e); }
	template <typename Part, int places>
	smartMemory(const smartExpression<Part, places> &)
	{
		static_assert(sizeof(Part) == 0, "Smart CUDA: the result of an operator cannot be kept with auto. write smartMemory<float> r = a + b;");
	}
	template <typename Part, int places>
	smartMemory &operator=(smartExpression<Part, places> &&e)
	{
		static_assert(!std::is_const<T>::value, "Smart CUDA: this memory is read-only");
		if (ptr == NULL && size() == 0 && owner == smartDetail::owned) // also an empty one with a shape, 0 x 5
		{
			smartOnDevice on(e.device() >= 0 ? e.device() : smartCurrentDevice());
			const smartSize *m = e.sizes();
			smartMemory fresh(smartDetail::owned, m[0], m[1], m[2], m[3], NULL, 0, true);
			take(fresh);
		}
		e.into(*this);
		return *this;
	}
	template <typename Part, int places>
	smartMemory &operator=(const smartExpression<Part, places> &)
	{
		static_assert(sizeof(Part) == 0, "Smart CUDA: the result of an operator cannot be kept with auto. write smartMemory<float> r = a + b;");
		return *this;
	}
	template <typename X> smartMemory &operator+=(X &&x) { return *this = *this + std::forward<X>(x); }
	template <typename X> smartMemory &operator-=(X &&x) { return *this = *this - std::forward<X>(x); }
	template <typename X> smartMemory &operator*=(X &&x) { return *this = *this * std::forward<X>(x); }
	template <typename X> smartMemory &operator/=(X &&x) { return *this = *this / std::forward<X>(x); }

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
		if (shares) smartDetail::waitForOtherDevices();
		if (size() > 0) smartDetail::copyBytes(result.data(), ptr, size() * sizeof(T));
		return result;
	}

	// one element, from anywhere. slow for GPU memory: meant for checking results
	Value get(smartSize i, smartSize j = 0, smartSize k = 0, smartSize w = 0) const
	{
		Value value;
		if (shares) smartDetail::waitForOtherDevices();
		smartDetail::copyBytes(&value, ptr + position(i, j, k, w), sizeof(T));
		return value;
	}

	// direct access, for CPU memory. pinned and unified memory: call smartWait() first if a kernel uses it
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
		if (n[3] > 1) throw smartError("a kernel has at most 3 directions. use smartFor4D, or launch it for each slice(w, 1) of this 4D array");
		return smartShape(n[0], n[1], n[2]);
	}
	T *data() const { return ptr; }
	bool owns() const { return owner == smartDetail::owned && ptr != NULL; } // true if this variable frees the memory
	int device() const { return gpu; } // the device that holds GPU memory

	// one line about it: flow: 640 x 480 float, 1.2 MB on GPU 0, from 0 to 9.5, mean 2.1, 3 NaN or infinite
	void print(const char *name = "") const { smartDetail::print(*this, name); }

	// borrow, peek and copy: all of the memory, or a part of it like slice()

	// the same memory: live, and it can be changed
	[[nodiscard]] smartMemory borrow() const { return smartMemory(ptr, n[0], n[1], n[2], n[3], gpu); }
	[[nodiscard]] smartMemory borrow(smartSize start, smartSize count) const { return slice(start, count); }

	// the same memory: live, but read-only
	[[nodiscard]] smartMemory<const Value, location> peek() const { return smartMemory<const Value, location>(ptr, n[0], n[1], n[2], n[3], gpu); }
	[[nodiscard]] smartMemory<const Value, location> peek(smartSize start, smartSize count) const { return slice(start, count).peek(); }

	// a snapshot: new memory in the same place, freed automatically
	[[nodiscard]] smartMemory<Value, location> copy() const
	{
		smartOnDevice on(location == smartDevice || location == smartUnified ? gpu : smartCurrentDevice());
		smartMemory<Value, location> snapshot(smartDetail::owned, n[0], n[1], n[2], n[3], NULL, 0, true);
		snapshot = *this;
		return snapshot;
	}
	[[nodiscard]] smartMemory<Value, location> copy(smartSize start, smartSize count) const { return slice(start, count).copy(); }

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
		else if (const char *problem = smartDetail::release(p, location)) smartFail("cleaning memory failed: %s", problem);
	}

	// for kernels: smartMemory converts to a smartView parameter by itself.
	// pinned host and unified memory can also be used in kernels, normal host memory cannot
	smartDetail::ViewFor<T, location> view() const { return smartDetail::ViewFor<T, location>(ptr, n[0], n[1], n[2], n[3]); }

	template <typename U, smartAccess access, int to, typename = typename std::enable_if<
		std::is_same<typename std::remove_const<U>::type, typename std::remove_const<T>::type>::value && (access == smartRead || !std::is_const<T>::value) &&
		(to == location || (to == smartDevice && (location == smartPinnedHost || location == smartUnified)))>::type>
	operator smartView<U, access, to>() const { return smartView<U, access, to>(ptr, n[0], n[1], n[2], n[3]); }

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
	int device = ptr == NULL ? 0 : smartDetail::checkLocation(ptr, location);
	return smartMemory<T, location>(ptr, x, y, z, w, device);
}
template <typename T>
[[nodiscard]] smartMemory<T, smartHost> smartBorrow(std::vector<T> &v) { return smartMemory<T, smartHost>(v.data(), (smartSize)v.size(), 1, 1, 1, 0); }
template <typename T>
[[nodiscard]] smartMemory<const T, smartHost> smartBorrow(const std::vector<T> &v) { return smartMemory<const T, smartHost>(v.data(), (smartSize)v.size(), 1, 1, 1, 0); }

namespace smartDetail
{
	// unified memory, used as memory of the GPU it was made on
	template <typename T, int location>
	smartMemory<T> asDevice(const smartMemory<T, location> &m)
	{
		if (location != smartDevice) // another GPU can still write it
		{
			if (m.device() != smartCurrentDevice()) smartWait();
			waitForOtherDevices();
		}
		return smartMemory<T>(m.data(), m.sizeX(), m.sizeY(), m.sizeZ(), m.sizeW(), m.device());
	}

	// before the current GPU uses memory that another GPU may still be writing to
	template <int location> void beforeUsing() { if (location == smartPinnedHost || location == smartUnified) waitForOtherDevices(); }
	// before the CPU reads or writes memory that kernels may still be using
	template <int location> void beforeReading() { if (location == smartPinnedHost || location == smartUnified) { smartWait(); waitForOtherDevices(); } }
}

// cleans memory from smartKeep, by its pointer or all of it
template <typename T> void smartClean(T *ptr) { smartDetail::keptList().clean((void *)ptr); }
inline void smartCleanAll() { smartDetail::keptList().cleanAll(); }
inline size_t smartKeptCount() { return smartDetail::keptList().count(); }

SMART_END
