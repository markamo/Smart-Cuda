/*
 *  SMART CUDA 0.3.0: the CPU cannot write to graphics memory, so windows copy the picture. Included by smartWindow.hpp
 */

#pragma once

#include "smartTarget.hpp"

SMART_BEGIN

namespace smartDetail
{
	inline int windowDevice() { return -1; }

	struct SharedBuffer
	{
		void share(GLuint) {}
		void release() {}
		void *borrow() { return NULL; }
		void giveBack() {}
		void giveBackAfterError() noexcept {}
	};
}

SMART_END
