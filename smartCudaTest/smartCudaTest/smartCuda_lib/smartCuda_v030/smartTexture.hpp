/*
 *  SMART CUDA 0.3: textures, to read between the elements of an array
 *
 *      smartTexture<float> terrain(heights);                 // copies the data into a texture
 *      smartTexture<uchar4> photo(picture, smartEdgeWrap);   // outside of the picture, it starts again
 *
 *      smartCompute sample(smartTextureView<float> terrain, smartView<float, smartWrite> out)
 *      {
 *          if (smartX() < out.size()) out[smartX()] = terrain(3.4f, 7.8f);
 *      }
 *      smartLaunch(sample, out.size(), terrain, out);
 *      terrain = heights;                                    // new data of the same shape
 *
 *  terrain(3, 7) is the element (3, 7), and terrain(3.5f, 7) is halfway to the next one. Bytes become numbers from 0 to 1.
 *  The GPU has hardware for this. It blends in 256 steps between two elements, and the CPU version exactly.
 */

#pragma once

#include "smartMemory.hpp"

SMART_BEGIN

// what is outside of the data: the last element, the data again from the start, the data backwards, or 0
enum smartEdge { smartEdgeSame, smartEdgeWrap, smartEdgeMirror, smartEdgeZero };

// smartSmooth: something between the elements. smartNearest: one of them, for classes and masks
enum smartResizing { smartSmooth, smartNearest };

namespace smartDetail
{
	// what a kernel gets: bytes and short numbers as 0 to 1
	template <typename T> struct TextureValue { static_assert(sizeof(T) == 0, "Smart CUDA: a texture can have float, float2, float4, unsigned char, unsigned short or uchar4 elements"); };
	template <> struct TextureValue<float> { typedef float type; };
	template <> struct TextureValue<float2> { typedef float2 type; };
	template <> struct TextureValue<float4> { typedef float4 type; };
	template <> struct TextureValue<unsigned char> { typedef float type; };
	template <> struct TextureValue<unsigned short> { typedef float type; };
	template <> struct TextureValue<uchar4> { typedef float4 type; };
}

SMART_END

// TextureStore and TexturePlace: how each target keeps a texture, and reads it
#ifdef SMART_CUDA
#include "smartTexture_cuda.hpp"
#else
#include "smartTexture_cpu.hpp"
#endif

SMART_BEGIN

// what a kernel receives. x, y and z are positions in elements, with fractions
template <typename T> class smartTextureView
{
	smartDetail::TexturePlace<T> place;
	smartSize nx, ny, nz;
public:
	typedef typename smartDetail::TextureValue<T>::type Value;
	smartTextureView(const smartDetail::TexturePlace<T> &_place, smartSize x, smartSize y, smartSize z) : place(_place), nx(x), ny(y), nz(z) {}

	smartAnywhere Value operator()(float x, float y = 0) const
	{
		assert(nz == 1 && "Smart CUDA: a 3D texture needs x, y and z");
		return place.template read2D<Value>(x, y);
	}
	smartAnywhere Value operator()(float x, float y, float z) const { return nz > 1 ? place.template read3D<Value>(x, y, z) : place.template read2D<Value>(x, y); }
	smartAnywhere smartSize sizeX() const { return nx; }
	smartAnywhere smartSize sizeY() const { return ny; }
	smartAnywhere smartSize sizeZ() const { return nz; }
};

// a copy of 1D, 2D or 3D data, made for reading. freed at the end of the scope
template <typename T> class smartTexture
{
	smartDetail::TextureStore<T> store;
	smartSize nx = 0, ny = 1, nz = 1;
	int gpu = 0;

	void take(smartTexture &other)
	{
		store = other.store; nx = other.nx; ny = other.ny; nz = other.nz; gpu = other.gpu;
		other.store = smartDetail::TextureStore<T>();
		other.nx = 0; other.ny = other.nz = 1;
	}
	void free() noexcept { if (nx > 0) { const int before = smartCurrentDevice(); smartDetail::returnToDevice(gpu); store.free(); smartDetail::returnToDevice(before); nx = 0; } }
	template <typename U, int location> static const T *check(const smartMemory<U, location> &data)
	{
		static_assert(std::is_same<typename std::remove_const<U>::type, T>::value, "Smart CUDA: the texture needs the same element type as the data");
		return data.data();
	}
public:
	// on the GPU that holds the data, or on the current one
	template <typename U, int location>
	explicit smartTexture(const smartMemory<U, location> &data, smartEdge edge = smartEdgeSame, smartResizing between = smartSmooth)
		: gpu(location == smartDevice ? data.device() : smartCurrentDevice())
	{
		const T *from = check(data);
		if (data.size() == 0) smartFail("a texture needs data");
		if (data.sizeW() > 1) smartFail("a texture has at most 3 directions. make one for each slice(w, 1) of this 4D array");
		smartOnDevice on(gpu);
		store.make(data.sizeX(), data.sizeY(), data.sizeZ(), edge, between == smartSmooth);
		nx = data.sizeX(); ny = data.sizeY(); nz = data.sizeZ();
		try { smartDetail::beforeUsing<location>(); store.fill(from, nx, ny, nz); }
		catch (...) { free(); throw; }
	}
	smartTexture(smartTexture &&other) noexcept { take(other); }
	smartTexture(const smartTexture &) = delete;
	smartTexture &operator=(const smartTexture &) = delete;
	smartTexture &operator=(smartTexture &&other) noexcept { if (this != &other) { free(); take(other); } return *this; } // another texture, for example with other edges
	~smartTexture() { free(); }

	// new data of the same shape
	template <typename U, int location> smartTexture &operator=(const smartMemory<U, location> &data)
	{
		const T *from = check(data);
		if (nx == 0 || data.sizeX() != nx || data.sizeY() != ny || data.sizeZ() != nz || data.sizeW() != 1)
			smartFail("the texture has %lld x %lld x %lld elements, and the data %lld x %lld x %lld", nx, ny, nz, data.sizeX(), data.sizeY(), data.sizeZ());
		smartOnDevice on(gpu);
		smartDetail::beforeUsing<location>();
		store.fill(from, nx, ny, nz);
		return *this;
	}

	smartSize sizeX() const { return nx; }
	smartSize sizeY() const { return ny; }
	smartSize sizeZ() const { return nz; }
	smartSize size() const { return nx * ny * nz; }
	int device() const { return gpu; }
	smartTextureView<T> view() const
	{
		if (nx == 0) smartFail("this texture is empty: it was moved to another variable");
		return smartTextureView<T>(store.place(nx, ny, nz), nx, ny, nz);
	}
	operator smartTextureView<T>() const { return view(); }
};

SMART_END
