/*
 *  SMART CUDA 0.3.0: what the library runs on
 *
 *  Everything that depends on the hardware is in smartTarget_cuda.hpp, and smartTarget_cuda_gl.hpp for
 *  windows. The rest of the library only uses the names defined there, so another target needs
 *  one more file like it.
 */

#pragma once

#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <type_traits>

// memory locations, the same as in v0.2
#ifndef smartHost
#define smartHost 0
#define smartDevice 1
#define smartPinnedHost 2
#endif

#define SMART_BEGIN
#define SMART_END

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
}

SMART_END

#include "smartTarget_cuda.hpp"
