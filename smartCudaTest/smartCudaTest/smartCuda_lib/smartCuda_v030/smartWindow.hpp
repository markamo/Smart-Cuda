/*
 *  SMART CUDA 0.3.0: live view of GPU data
 *
 *      smartWindow window(800, 800, "heat");
 *      while (window.isOpen()) { ...compute...; window.show(grid); }
 *
 *  The window lends its graphics memory to CUDA, so data on the GPU that draws the screen is
 *  shown without going through the CPU. Data on another GPU or on the CPU is copied first.
 *
 *  Optional: needs GLFW and OpenGL. With CMake, link to smartCudaWindow.
 */

#pragma once

#include "smartMemory.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <GL/gl.h>
#include <GLFW/glfw3.h>
#include <cuda_gl_interop.h>
#include <thrust/execution_policy.h>
#include <thrust/transform_reduce.h>
#include <cmath>
#include <cstddef>

namespace smartDetail
{
	struct Range { float low, high; };

	template <typename T> struct ToRange
	{
		__host__ __device__ Range operator()(const T &value) const
		{
			float v = (float)value;
			Range none = {INFINITY, -INFINITY}, one = {v, v};
			return v - v == 0 ? one : none; // ignores NaN and infinity
		}
	};
	struct JoinRanges
	{
		__host__ __device__ Range operator()(const Range &a, const Range &b) const
		{
			Range r = {a.low < b.low ? a.low : b.low, a.high > b.high ? a.high : b.high};
			return r;
		}
	};

	// the "inferno" color map, black - purple - orange - yellow, as a polynomial fit
	__host__ __device__ inline uchar4 heatColor(float t)
	{
		const float c[7][3] = {
			{0.0002189f, 0.0016510f, -0.0194809f}, {0.1065134f, 0.5639564f, 3.9327124f}, {11.6024931f, -3.9728540f, -15.9423941f},
			{-41.7039961f, 17.4363989f, 44.3541452f}, {77.1629357f, -33.4023589f, -81.8073093f}, {-71.3194282f, 32.6260643f, 73.2095199f},
			{25.1311262f, -12.2426690f, -23.0703250f}};
		unsigned char rgb[3];
		for (int i = 0; i < 3; i++)
		{
			float v = 0;
			for (int p = 6; p >= 0; p--) v = v * t + c[p][i];
			v = v < 0 ? 0 : v > 1 ? 1 : v;
			rgb[i] = (unsigned char)(v * 255 + 0.5f);
		}
		return make_uchar4(rgb[0], rgb[1], rgb[2], 255);
	}

	template <typename T>
	__global__ void colorKernel(smartView<const T> data, smartView<uchar4> colors, float low, float high)
	{
		smartSize i = threadIdx.x + (smartSize)blockIdx.x * blockDim.x;
		if (i >= data.size()) return;
		float v = (float)data[i];
		float t = high > low ? (v - low) / (high - low) : 0.0f;
		if (v != v) { colors[i] = make_uchar4(128, 128, 128, 255); return; } // NaN is gray
		colors[i] = heatColor(t < 0 ? 0 : t > 1 ? 1 : t);
	}
}

class smartWindow
{
	typedef void (APIENTRY *GenBuffers)(GLsizei, GLuint *);
	typedef void (APIENTRY *DeleteBuffers)(GLsizei, const GLuint *);
	typedef void (APIENTRY *BindBuffer)(GLenum, GLuint);
	typedef void (APIENTRY *BufferData)(GLenum, std::ptrdiff_t, const void *, GLenum);
	enum { UNPACK_BUFFER = 0x88EC, STREAM_DRAW = 0x88E0, EDGE_CLAMP = 0x812F };

	GLFWwindow *window = NULL;
	std::string title;
	GenBuffers genBuffers = NULL;
	DeleteBuffers deleteBuffers = NULL;
	BindBuffer bindBuffer = NULL;
	BufferData bufferData = NULL;
	GLuint texture = 0, buffer = 0;
	cudaGraphicsResource *resource = NULL; // the graphics memory that CUDA borrows
	int gpu = -1;                          // the GPU that draws this window, -1 if CUDA cannot share with it
	int nx = 0, ny = 0;                    // size of the data
	int left = 0, bottom = 0, width = 1, height = 1; // where the data is drawn, in pixels
	smartMemory<uchar4> colors;            // used when the data is not on the GPU of the window
	double lastTime = 0;
	int frames = 0;

	static int &openWindows() { static int count = 0; return count; }

	template <typename F> void load(F &function, const char *name)
	{
		function = (F)glfwGetProcAddress(name);
		if (function == NULL) throw smartError(std::string("the graphics driver has no ") + name);
	}

	void close()
	{
		if (window != NULL)
		{
			glfwMakeContextCurrent(window);
			releaseImage();
			glfwDestroyWindow(window);
			window = NULL;
		}
		if (--openWindows() == 0) glfwTerminate();
	}

	void releaseImage()
	{
		if (resource != NULL) cudaGraphicsUnregisterResource(resource);
		if (buffer != 0) deleteBuffers(1, &buffer);
		if (texture != 0) glDeleteTextures(1, &texture);
		resource = NULL; buffer = 0; texture = 0; nx = 0; ny = 0;
	}

	void prepareImage(smartSize x, smartSize y)
	{
		if (x == nx && y == ny) return;
		GLint largest = 0;
		glGetIntegerv(GL_MAX_TEXTURE_SIZE, &largest);
		if (x > largest || y > largest)
			throw smartError("cannot show " + std::to_string(x) + " x " + std::to_string(y) + ", the largest is " + std::to_string(largest) + ". show a slice instead");
		releaseImage();

		glGenTextures(1, &texture);
		glBindTexture(GL_TEXTURE_2D, texture);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, EDGE_CLAMP);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, EDGE_CLAMP);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, (GLsizei)x, (GLsizei)y, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
		if (gpu >= 0)
		{
			genBuffers(1, &buffer);
			bindBuffer(UNPACK_BUFFER, buffer);
			bufferData(UNPACK_BUFFER, (std::ptrdiff_t)(x * y * 4), NULL, STREAM_DRAW);
			bindBuffer(UNPACK_BUFFER, 0);
			smartOnDevice on(gpu);
			smartCheck(cudaGraphicsGLRegisterBuffer(&resource, buffer, cudaGraphicsRegisterFlagsWriteDiscard), "sharing graphics memory");
		}
		nx = (int)x; ny = (int)y;
	}

	// colors the data into memory on the same GPU
	template <typename T>
	static void color(const smartMemory<T> &data, const smartMemory<uchar4> &target, float low, float high)
	{
		smartOnDevice on(data.device());
		smartDetail::colorKernel<typename std::remove_const<T>::type><<<(unsigned int)((data.size() + 255) / 256), 256>>>(data, target, low, high);
		smartCheck(cudaGetLastError(), "coloring the data");
	}

	template <typename T> void prepareColors(const smartMemory<T> &data)
	{
		if (colors.size() == data.size() && colors.device() == data.device()) return;
		smartOnDevice on(data.device());
		auto fresh = smartOwn<uchar4>(data.size());
		swap(colors, fresh);
	}

	void draw()
	{
		int w, h;
		glfwGetFramebufferSize(window, &w, &h);
		if (w > 0 && h > 0)
		{
			// as large as possible, without changing the proportions
			double scale = (double)w / nx < (double)h / ny ? (double)w / nx : (double)h / ny;
			width = (int)(nx * scale + 0.5); height = (int)(ny * scale + 0.5);
			if (width < 1) width = 1;
			if (height < 1) height = 1;
			left = (w - width) / 2; bottom = (h - height) / 2;
			glViewport(0, 0, w, h);
			glClear(GL_COLOR_BUFFER_BIT);
			glViewport(left, bottom, width, height);
			glEnable(GL_TEXTURE_2D);
			glBegin(GL_QUADS); // row 0 is at the top
			glTexCoord2f(0, 1); glVertex2f(-1, -1);
			glTexCoord2f(1, 1); glVertex2f(1, -1);
			glTexCoord2f(1, 0); glVertex2f(1, 1);
			glTexCoord2f(0, 0); glVertex2f(-1, 1);
			glEnd();
		}
		glfwSwapBuffers(window);

		frames++;
		double now = glfwGetTime();
		if (now - lastTime >= 1)
		{
			glfwSetWindowTitle(window, (title + " - " + std::to_string((int)(frames / (now - lastTime) + 0.5)) + " fps").c_str());
			lastTime = now; frames = 0;
		}
	}

	template <typename T> void showOnGpu(const smartMemory<T> &data, float low, float high)
	{
		if (data.size() == 0) throw smartError("there is no data to show");
		if (data.sizeZ() > 1 || data.sizeW() > 1) throw smartError("only 1D and 2D data can be shown. use slice() to show one plane");
		if (!(low < high) && !(low == high)) // automatic range
		{
			smartOnDevice on(data.device());
			smartDetail::Range none = {INFINITY, -INFINITY};
			smartDetail::Range r = thrust::transform_reduce(thrust::device, data.data(), data.data() + data.size(),
				smartDetail::ToRange<typename std::remove_const<T>::type>(), none, smartDetail::JoinRanges());
			low = r.low; high = r.high;
		}
		glfwMakeContextCurrent(window);
		prepareImage(data.sizeX(), data.sizeY());
		glBindTexture(GL_TEXTURE_2D, texture);

		if (gpu >= 0)
		{
			if (data.device() != gpu) { prepareColors(data); color(data, colors, low, high); }
			smartOnDevice on(gpu);
			smartCheck(cudaGraphicsMapResources(1, &resource), "borrowing graphics memory");
			try
			{
				uchar4 *pixels = NULL;
				size_t bytes = 0;
				smartCheck(cudaGraphicsResourceGetMappedPointer((void **)&pixels, &bytes, resource), "borrowing graphics memory");
				auto target = smartBorrow(pixels, data.size());
				if (data.device() == gpu) color(data, target, low, high);
				else target = colors; // from the other GPU
			}
			catch (...) { cudaGraphicsUnmapResources(1, &resource); throw; }
			smartCheck(cudaGraphicsUnmapResources(1, &resource), "returning graphics memory");
			bindBuffer(UNPACK_BUFFER, buffer);
			glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, nx, ny, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
			bindBuffer(UNPACK_BUFFER, 0);
		}
		else // through the CPU, for example on a remote desktop
		{
			prepareColors(data);
			color(data, colors, low, high);
			std::vector<uchar4> pixels = colors.toVector();
			glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, nx, ny, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
		}
		draw();
	}

public:
	explicit smartWindow(int w = 800, int h = 600, const std::string &_title = "Smart CUDA", bool visible = true) : title(_title)
	{
		if (openWindows() == 0 && !glfwInit())
		{
			const char *reason = NULL;
			glfwGetError(&reason);
			throw smartError(std::string("cannot open a window: ") + (reason ? reason : "no display"));
		}
		openWindows()++;
		try
		{
			glfwDefaultWindowHints();
			glfwWindowHint(GLFW_VISIBLE, visible ? GLFW_TRUE : GLFW_FALSE);
			window = glfwCreateWindow(w, h, title.c_str(), NULL, NULL);
			if (window == NULL)
			{
				const char *reason = NULL;
				glfwGetError(&reason);
				throw smartError(std::string("cannot open a window: ") + (reason ? reason : "unknown reason"));
			}
			glfwMakeContextCurrent(window);
			glfwSwapInterval(visible ? 1 : 0); // follow the refresh rate of the screen
			load(genBuffers, "glGenBuffers");
			load(deleteBuffers, "glDeleteBuffers");
			load(bindBuffer, "glBindBuffer");
			load(bufferData, "glBufferData");

			unsigned int count = 0;
			int device = -1;
			if (cudaGLGetDevices(&count, &device, 1, cudaGLDeviceListAll) == cudaSuccess && count > 0) gpu = device;
			else cudaGetLastError(); // not an error: the CPU path is used
			lastTime = glfwGetTime();
		}
		catch (...) { close(); throw; }
	}
	~smartWindow() { close(); }
	smartWindow(const smartWindow &) = delete;
	smartWindow &operator=(const smartWindow &) = delete;

	// false once the user closes the window or presses Escape. call it once per frame
	bool isOpen()
	{
		glfwPollEvents();
		if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) glfwSetWindowShouldClose(window, GLFW_TRUE);
		return !glfwWindowShouldClose(window);
	}

	// draws 1D or 2D data as colors, with sizeX across and row 0 at the top.
	// values from low (black) to high (yellow). without them, the smallest and largest values are used
	template <typename T, int location>
	void show(const smartMemory<T, location> &data, float low = NAN, float high = NAN)
	{
		static_assert(std::is_arithmetic<typename std::remove_const<T>::type>::value, "Smart CUDA: only numbers can be shown");
		if constexpr (location == smartDevice) showOnGpu(data, low, high);
		else
		{
			smartOnDevice on(gpu >= 0 ? gpu : smartCurrentDevice());
			smartMemory<typename std::remove_const<T>::type> onGpu;
			onGpu = data;
			showOnGpu(onGpu, low, high);
		}
	}

	// true while the left mouse button is held over the data, with the position in the data
	bool mouse(smartSize &i, smartSize &j)
	{
		if (nx == 0 || glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) != GLFW_PRESS) return false;
		double x, y;
		int w, h, fw, fh;
		glfwGetCursorPos(window, &x, &y);
		glfwGetWindowSize(window, &w, &h);
		glfwGetFramebufferSize(window, &fw, &fh);
		if (w == 0 || h == 0) return false;
		x = (x * fw / w - left) / width;
		y = (y * fh / h - (fh - bottom - height)) / height;
		if (x < 0 || x >= 1 || y < 0 || y >= 1) return false;
		i = (smartSize)(x * nx); j = (smartSize)(y * ny);
		return true;
	}

	// the colors last shown, one for each element
	std::vector<uchar4> image()
	{
		std::vector<uchar4> pixels((size_t)nx * ny);
		if (pixels.empty()) return pixels;
		glfwMakeContextCurrent(window);
		glBindTexture(GL_TEXTURE_2D, texture);
		glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
		return pixels;
	}

	// saves the colors last shown as a .ppm picture
	void save(const std::string &path)
	{
		std::vector<uchar4> pixels = image();
		if (pixels.empty()) throw smartError("nothing has been shown yet");
		FILE *file = fopen(path.c_str(), "wb");
		if (file == NULL) throw smartError("cannot write " + path);
		fprintf(file, "P6\n%d %d\n255\n", nx, ny);
		for (const uchar4 &p : pixels) { fputc(p.x, file); fputc(p.y, file); fputc(p.z, file); }
		if (fclose(file) != 0) throw smartError("cannot write " + path);
	}

	// the GPU that draws this window, or -1 if the data has to go through the CPU
	int device() const { return gpu; }
};
