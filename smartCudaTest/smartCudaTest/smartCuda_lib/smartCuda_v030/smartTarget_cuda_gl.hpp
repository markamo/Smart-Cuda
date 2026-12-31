/*
 *  SMART CUDA 0.3.4: sharing graphics memory with NVIDIA GPUs. Included by smartWindow.hpp, after OpenGL
 */

#pragma once

#include "smartTarget.hpp"
#include <cuda_gl_interop.h>

namespace smartDetail
{
	// the GPU that draws the current window, or -1 if CUDA cannot share memory with it
	inline int windowDevice()
	{
		unsigned int count = 0;
		int device = -1;
		if (cudaGLGetDevices(&count, &device, 1, cudaGLDeviceListAll) == cudaSuccess && count > 0) return device;
		cudaGetLastError(); // not an error: the CPU path is used
		return -1;
	}

	// an OpenGL buffer that kernels can write to, between borrow() and giveBack()
	class SharedBuffer
	{
		cudaGraphicsResource *resource = NULL;
	public:
		void share(GLuint buffer) { smartCheck(cudaGraphicsGLRegisterBuffer(&resource, buffer, cudaGraphicsRegisterFlagsWriteDiscard), "sharing graphics memory"); }
		void release()
		{
			if (resource != NULL) cudaGraphicsUnregisterResource(resource);
			resource = NULL;
		}
		void *borrow()
		{
			smartCheck(cudaGraphicsMapResources(1, &resource), "borrowing graphics memory");
			void *pointer = NULL;
			size_t bytes = 0;
			cudaError_t status = cudaGraphicsResourceGetMappedPointer(&pointer, &bytes, resource);
			if (status != cudaSuccess) cudaGraphicsUnmapResources(1, &resource);
			smartCheck(status, "borrowing graphics memory");
			return pointer;
		}
		void giveBack() { smartCheck(cudaGraphicsUnmapResources(1, &resource), "returning graphics memory"); }
		void giveBackAfterError() noexcept { cudaGraphicsUnmapResources(1, &resource); }
	};
}
