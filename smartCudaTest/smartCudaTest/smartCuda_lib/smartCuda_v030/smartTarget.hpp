/*
 *  SMART CUDA 0.3.0: what the library runs on
 *
 *  nvcc compiles for NVIDIA GPUs, and any other C++ compiler for the CPU. Everything that depends on
 *  this is in smartTarget_cuda.hpp and smartTarget_cpu.hpp, and for windows in the files with _gl.
 *  The rest of the library only uses the names defined there, so another target needs one more file like them.
 */

#pragma once

#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <type_traits>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#include <chrono>
#else
#include <time.h>
#endif

// memory locations, the same as in v0.2
#ifndef smartHost
#define smartHost 0
#define smartDevice 1
#define smartPinnedHost 2
#endif

// the CPU version has other names for the linker, so files compiled for different targets cannot be mixed up
#ifdef __CUDACC__
#define SMART_BEGIN
#define SMART_END
#else
#define SMART_BEGIN inline namespace smartOnCpu {
#define SMART_END }
#endif

SMART_BEGIN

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

namespace smartDetail
{
	inline const char *name(int location)
	{
		return location == smartHost ? "host" : location == smartDevice ? "device" : "pinned host";
	}
	enum PointerKind { cpuPointer, gpuPointer, otherPointer }; // other: usable by both, or not known

	// a clock, in seconds
	inline double seconds()
	{
#ifdef _WIN32
		return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
#else
		timespec now;
		clock_gettime(CLOCK_MONOTONIC, &now);
		return now.tv_sec + now.tv_nsec * 1e-9;
#endif
	}

	// the first line of a file that starts with a word, or an empty text
	inline void findLine(const char *path, const char *word, char *line, int size)
	{
		line[0] = 0;
		FILE *file = fopen(path, "r");
		if (file == NULL) return;
		while (fgets(line, size, file) != NULL && strncmp(line, word, strlen(word)) != 0) line[0] = 0;
		fclose(file);
		line[strcspn(line, "\n")] = 0;
	}

	inline smartSize partStart(smartSize size, smartSize part, smartSize parts) { return size / parts * part + (part < size % parts ? part : size % parts); }

	// CPU work on many elements: calls work(part, from, to) for up to hostParts parts, on all cores with OpenMP.
	// the parts do not depend on the number of cores, so neither do the results
	const int hostParts = 64;
	inline int partsFor(smartSize size) { return size < 65536 ? 1 : hostParts; }
	template <typename F> void inParts(smartSize size, const F &work)
	{
		const int parts = partsFor(size);
#ifdef _OPENMP
		#pragma omp parallel for schedule(static) if (parts > 1)
#endif
		for (int part = 0; part < parts; part++) work(part, partStart(size, part, parts), partStart(size, part + 1, parts));
	}
}

SMART_END

#ifdef __CUDACC__
#include "smartTarget_cuda.hpp"
#else
#include "smartTarget_cpu.hpp"
#endif
