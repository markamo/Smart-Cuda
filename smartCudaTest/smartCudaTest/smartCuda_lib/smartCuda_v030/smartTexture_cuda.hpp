/*
 *  SMART CUDA 0.3: textures on NVIDIA GPUs. Included by smartTexture.hpp
 */

#pragma once

namespace smartDetail
{
	template <typename T> struct TexturePlace
	{
		cudaTextureObject_t object;
		float scaleX, scaleY, scaleZ; // CUDA only wraps and mirrors positions from 0 to 1

		// the middle of the first element is at 0.5 in CUDA, and at 0 here
		template <typename Value> smartAnywhere Value read2D(float x, float y) const
		{
#ifdef __CUDA_ARCH__
			return tex2D<Value>(object, (x + 0.5f) * scaleX, (y + 0.5f) * scaleY);
#else
			(void)x; (void)y;
			assert(false && "Smart CUDA: textures can only be read in kernels");
			return Value();
#endif
		}
		template <typename Value> smartAnywhere Value read3D(float x, float y, float z) const
		{
#ifdef __CUDA_ARCH__
			return tex3D<Value>(object, (x + 0.5f) * scaleX, (y + 0.5f) * scaleY, (z + 0.5f) * scaleZ);
#else
			(void)x; (void)y; (void)z;
			assert(false && "Smart CUDA: textures can only be read in kernels");
			return Value();
#endif
		}
	};

	template <typename T> struct TextureStore
	{
		cudaArray_t array = NULL;
		cudaTextureObject_t object = 0;
		bool scaled = false;

		void make(smartSize nx, smartSize ny, smartSize nz, smartEdge edge, bool blended)
		{
			const cudaChannelFormatDesc format = cudaCreateChannelDesc<T>();
			smartCheck(cudaMalloc3DArray(&array, &format, make_cudaExtent(nx, ny, nz > 1 ? nz : 0)), "making a texture of %lld x %lld x %lld elements", nx, ny, nz);
			cudaResourceDesc from;
			memset(&from, 0, sizeof(from));
			from.resType = cudaResourceTypeArray;
			from.res.array.array = array;
			cudaTextureDesc how;
			memset(&how, 0, sizeof(how));
			for (int d = 0; d < 3; d++)
				how.addressMode[d] = edge == smartEdgeWrap ? cudaAddressModeWrap : edge == smartEdgeMirror ? cudaAddressModeMirror : edge == smartEdgeZero ? cudaAddressModeBorder : cudaAddressModeClamp;
			how.filterMode = blended ? cudaFilterModeLinear : cudaFilterModePoint;
			how.readMode = std::is_same<T, typename TextureValue<T>::type>::value ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
			scaled = edge == smartEdgeWrap || edge == smartEdgeMirror;
			how.normalizedCoords = scaled;
			const cudaError_t status = cudaCreateTextureObject(&object, &from, &how, NULL);
			if (status != cudaSuccess) { cudaFreeArray(array); array = NULL; }
			smartCheck(status, "making a texture");
		}
		void fill(const T *from, smartSize nx, smartSize ny, smartSize nz)
		{
			cudaMemcpy3DParms copy;
			memset(&copy, 0, sizeof(copy));
			copy.srcPtr = make_cudaPitchedPtr((void *)from, nx * sizeof(T), nx, ny);
			copy.dstArray = array;
			copy.extent = make_cudaExtent(nx, ny, nz);
			copy.kind = cudaMemcpyDefault;
			smartCheck(cudaMemcpy3D(&copy), "copying data to a texture");
		}
		void free() noexcept
		{
			cudaDeviceSynchronize(); // a kernel may still read it
			if (object != 0) cudaDestroyTextureObject(object);
			if (array != NULL) cudaFreeArray(array);
		}
		TexturePlace<T> place(smartSize nx, smartSize ny, smartSize nz) const
		{
			return TexturePlace<T>{object, scaled ? 1.0f / nx : 1, scaled ? 1.0f / ny : 1, scaled ? 1.0f / nz : 1};
		}
	};
}
