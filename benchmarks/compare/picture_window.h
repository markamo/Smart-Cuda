// A window for the plain CUDA and Thrust programs. CUDA has none, so every such program needs something like this.
// A kernel writes the colors straight into a buffer of OpenGL. If that is not possible, they go through the CPU.
#pragma once
#define GL_GLEXT_PROTOTYPES
#include <GLFW/glfw3.h>
#include <GL/glext.h>
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s\n", cudaGetErrorString(e)); exit(1); } } while (0)

// from black over purple, red and orange to yellow
__host__ __device__ inline uchar4 heatColor(float value, float low, float high)
{
	const float c[7][3] = {
		{0.0002189f, 0.0016510f, -0.0194809f}, {0.1065134f, 0.5639564f, 3.9327124f}, {11.6024931f, -3.9728540f, -15.9423941f},
		{-41.7039961f, 17.4363989f, 44.3541452f}, {77.1629357f, -33.4023589f, -81.8073093f}, {-71.3194282f, 32.6260643f, 73.2095199f},
		{25.1311262f, -12.2426690f, -23.0703250f}};
	float t = (value - low) / (high - low);
	t = t < 0 ? 0 : t > 1 ? 1 : t;
	unsigned char rgb[3];
	for (int i = 0; i < 3; i++)
	{
		float v = 0;
		for (int p = 6; p >= 0; p--) v = v * t + c[p][i];
		rgb[i] = (unsigned char)((v < 0 ? 0 : v > 1 ? 1 : v) * 255 + 0.5f);
	}
	return make_uchar4(rgb[0], rgb[1], rgb[2], 255);
}

class PictureWindow
{
	int w, h;
	GLFWwindow *window;
	GLuint buffer = 0;
	cudaGraphicsResource *resource = NULL; // the buffer, as CUDA sees it
	uchar4 *own = NULL;                    // used if CUDA and OpenGL cannot share memory
	std::vector<uchar4> pixels;

public:
	PictureWindow(int _w, int _h, const char *title, bool visible) : w(_w), h(_h), pixels((size_t)_w * _h)
	{
		if (!glfwInit()) { printf("no display\n"); exit(77); }
		glfwWindowHint(GLFW_VISIBLE, visible);
		window = glfwCreateWindow(w * 3 / 2, h * 3 / 2, title, NULL, NULL);
		if (window == NULL) { printf("cannot open a window\n"); exit(77); }
		glfwMakeContextCurrent(window);
		glfwSwapInterval(visible);
		glGenBuffers(1, &buffer);
		glBindBuffer(GL_PIXEL_UNPACK_BUFFER, buffer);
		glBufferData(GL_PIXEL_UNPACK_BUFFER, (size_t)w * h * 4, NULL, GL_STREAM_DRAW);
		if (cudaGraphicsGLRegisterBuffer(&resource, buffer, cudaGraphicsRegisterFlagsWriteDiscard) != cudaSuccess)
		{
			cudaGetLastError();
			resource = NULL;
			CHECK(cudaMalloc(&own, (size_t)w * h * 4));
		}
	}
	~PictureWindow()
	{
		if (resource != NULL) cudaGraphicsUnregisterResource(resource);
		cudaFree(own);
		glDeleteBuffers(1, &buffer);
		glfwDestroyWindow(window);
		glfwTerminate();
	}
	PictureWindow(const PictureWindow &) = delete;
	PictureWindow &operator=(const PictureWindow &) = delete;

	bool isOpen()
	{
		glfwPollEvents();
		return !glfwWindowShouldClose(window) && glfwGetKey(window, GLFW_KEY_ESCAPE) != GLFW_PRESS;
	}
	// GPU memory for the colors of the next picture. only valid until show()
	uchar4 *begin()
	{
		if (resource == NULL) return own;
		uchar4 *pointer;
		size_t bytes;
		CHECK(cudaGraphicsMapResources(1, &resource));
		CHECK(cudaGraphicsResourceGetMappedPointer((void **)&pointer, &bytes, resource));
		return pointer;
	}
	void show()
	{
		if (resource != NULL) CHECK(cudaGraphicsUnmapResources(1, &resource));
		else
		{
			CHECK(cudaMemcpy(pixels.data(), own, pixels.size() * 4, cudaMemcpyDeviceToHost));
			glBufferSubData(GL_PIXEL_UNPACK_BUFFER, 0, pixels.size() * 4, pixels.data());
		}
		int x, y;
		glfwGetFramebufferSize(window, &x, &y);
		glViewport(0, 0, x, y);
		glRasterPos2f(-1, 1); // the first row is at the top
		glPixelZoom((float)x / w, -(float)y / h);
		glDrawPixels(w, h, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
		glfwSwapBuffers(window);
	}
	void label(const char *text) { glfwSetWindowTitle(window, text); }
	void save(const char *path) // the last picture, as .ppm
	{
		glGetBufferSubData(GL_PIXEL_UNPACK_BUFFER, 0, pixels.size() * 4, pixels.data());
		FILE *file = fopen(path, "wb");
		if (file == NULL) { printf("cannot write %s\n", path); exit(1); }
		fprintf(file, "P6\n%d %d\n255\n", w, h);
		for (uchar4 p : pixels) { fputc(p.x, file); fputc(p.y, file); fputc(p.z, file); }
		fclose(file);
	}
};
