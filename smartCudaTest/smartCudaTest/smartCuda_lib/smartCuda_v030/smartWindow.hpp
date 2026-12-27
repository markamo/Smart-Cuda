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

#include "smartPipeline.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <GL/gl.h>
#include <GLFW/glfw3.h>
#include <cuda_gl_interop.h>
#include <cstddef>

namespace smartDetail
{
	// both sides of a divider, or an effect on top of the data it came from
	struct Compose { Range base, effect; smartSize divider; bool overlay; smartColors colors; };

	template <typename T>
	__global__ void composeKernel(smartView<const T> base, smartView<const T> effect, smartView<uchar4> pixels, Compose how)
	{
		smartSize i = smartX();
		if (i >= base.size()) return;
		smartSize x = i % base.sizeX();
		float a = scaled((float)base[i], how.base), b = scaled((float)effect[i], how.effect);
		if (how.overlay) // the data in gray, and the effect in color where it is strong
		{
			uchar4 under = colorOf(a, smartGray), over = colorOf(b, smartHeat);
			float mix = b < 0 ? 1.0f : b;
			pixels[i] = make_uchar4((unsigned char)(under.x + (over.x - under.x) * mix), (unsigned char)(under.y + (over.y - under.y) * mix),
				(unsigned char)(under.z + (over.z - under.z) * mix), 255);
		}
		else pixels[i] = x == how.divider ? make_uchar4(255, 160, 0, 255) : colorOf(x < how.divider ? a : b, how.colors);
	}

	// 5 x 7 letters, from space to ~. one byte for each column, lowest bit at the top
	inline const unsigned char *letter(char c)
	{
		static const unsigned char letters[95][5] = {
			{0,0,0,0,0}, {0,0,95,0,0}, {0,7,0,7,0}, {20,127,20,127,20}, {36,42,127,42,18}, {35,19,8,100,98}, {54,73,86,32,80}, {0,8,7,3,0},
			{0,28,34,65,0}, {0,65,34,28,0}, {42,28,127,28,42}, {8,8,62,8,8}, {0,128,112,48,0}, {8,8,8,8,8}, {0,0,96,96,0}, {32,16,8,4,2},
			{62,81,73,69,62}, {0,66,127,64,0}, {114,73,73,73,70}, {33,65,73,77,51}, {24,20,18,127,16}, {39,69,69,69,57}, {60,74,73,73,49}, {65,33,17,9,7},
			{54,73,73,73,54}, {70,73,73,41,30}, {0,0,20,0,0}, {0,64,52,0,0}, {0,8,20,34,65}, {20,20,20,20,20}, {0,65,34,20,8}, {2,1,89,9,6},
			{62,65,93,89,78}, {124,18,17,18,124}, {127,73,73,73,54}, {62,65,65,65,34}, {127,65,65,65,62}, {127,73,73,73,65}, {127,9,9,9,1}, {62,65,65,81,115},
			{127,8,8,8,127}, {0,65,127,65,0}, {32,64,65,63,1}, {127,8,20,34,65}, {127,64,64,64,64}, {127,2,28,2,127}, {127,4,8,16,127}, {62,65,65,65,62},
			{127,9,9,9,6}, {62,65,81,33,94}, {127,9,25,41,70}, {38,73,73,73,50}, {3,1,127,1,3}, {63,64,64,64,63}, {31,32,64,32,31}, {63,64,56,64,63},
			{99,20,8,20,99}, {3,4,120,4,3}, {97,89,73,77,67}, {0,127,65,65,65}, {2,4,8,16,32}, {0,65,65,65,127}, {4,2,1,2,4}, {64,64,64,64,64},
			{0,3,7,8,0}, {32,84,84,120,64}, {127,40,68,68,56}, {56,68,68,68,40}, {56,68,68,40,127}, {56,84,84,84,24}, {0,8,126,9,2}, {24,164,164,156,120},
			{127,8,4,4,120}, {0,68,125,64,0}, {32,64,64,61,0}, {127,16,40,68,0}, {0,65,127,64,0}, {124,4,120,4,120}, {124,8,4,4,120}, {56,68,68,68,56},
			{252,24,36,36,24}, {24,36,36,24,252}, {124,8,4,4,8}, {72,84,84,84,36}, {4,4,63,68,36}, {60,64,64,32,124}, {28,32,64,32,28}, {60,64,48,64,60},
			{68,40,16,40,68}, {76,144,144,144,124}, {68,100,84,76,68}, {0,8,54,65,0}, {0,0,119,0,0}, {0,65,54,8,0}, {2,1,2,4,2}};
		return letters[c < 32 || c > 126 ? '?' - 32 : c - 32];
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
	char title[128];
	char text[256] = "";                 // drawn on top of the data
	bool wasPressed[GLFW_KEY_LAST + 1] = {};
	int chosen = -1;                       // the layer of a pipeline, -1 is the last one
	bool overlaid = false;                 // the view of a pipeline: divider or overlay
	float divider = 0.5f;
	int snapshots = 0;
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
		if (function == NULL) smartFail("the graphics driver has no %s", name);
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
			smartFail("cannot show %lld x %lld, the largest is %d. show a slice instead", x, y, (int)largest);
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
			glColor4f(1, 1, 1, 1);
			glBegin(GL_QUADS); // row 0 is at the top
			glTexCoord2f(0, 1); glVertex2f(-1, -1);
			glTexCoord2f(1, 1); glVertex2f(1, -1);
			glTexCoord2f(1, 0); glVertex2f(1, 1);
			glTexCoord2f(0, 0); glVertex2f(-1, 1);
			glEnd();
			drawText(w, h);
		}
		glfwSwapBuffers(window);

		frames++;
		double now = glfwGetTime();
		if (now - lastTime >= 1)
		{
			char line[160];
			snprintf(line, sizeof(line), "%s - %d fps", title, (int)(frames / (now - lastTime) + 0.5));
			glfwSetWindowTitle(window, line);
			lastTime = now; frames = 0;
		}
	}

	// paint(pixels) colors the data into memory on the given GPU
	template <typename Paint> void present(smartSize x, smartSize y, int device, const Paint &paint)
	{
		glfwMakeContextCurrent(window);
		prepareImage(x, y);
		glBindTexture(GL_TEXTURE_2D, texture);
		if (device != gpu && (colors.size() != x * y || colors.device() != device))
		{
			smartOnDevice on(device);
			auto fresh = smartOwn<uchar4>(x * y);
			swap(colors, fresh);
		}
		if (device != gpu) paint(colors);

		if (gpu >= 0)
		{
			smartOnDevice on(gpu);
			smartCheck(cudaGraphicsMapResources(1, &resource), "borrowing graphics memory");
			try
			{
				uchar4 *pixels = NULL;
				size_t bytes = 0;
				smartCheck(cudaGraphicsResourceGetMappedPointer((void **)&pixels, &bytes, resource), "borrowing graphics memory");
				auto target = smartBorrow(pixels, x * y);
				if (device == gpu) paint(target);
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
			std::vector<uchar4> pixels = colors.toVector();
			glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, nx, ny, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
		}
		draw();
	}

	template <typename T>
	void presentTwo(const smartMemory<T> &base, const smartMemory<T> &effect, smartDetail::Range a, smartDetail::Range b, bool overlay, smartColors how)
	{
		smartDetail::checkPicture(base);
		smartDetail::checkPicture(effect);
		if (base.sizeX() != effect.sizeX() || base.sizeY() != effect.sizeY()) smartFail("only data of the same size can be compared");
		smartSize i, j;
		if (!overlay && mouse(i, j)) divider = (i + 0.5f) / nx;
		smartDetail::Compose compose = {a, b, (smartSize)(divider * base.sizeX()), overlay, how};
		present(base.sizeX(), base.sizeY(), base.device(), [&](const smartMemory<uchar4> &pixels) {
			smartLaunch(smartDetail::composeKernel<typename std::remove_const<T>::type>, base.size(), base, effect, pixels, compose);
		});
	}

	// white letters on a dark box, in the top left corner. \n starts a new line
	void drawText(int w, int h)
	{
		if (text[0] == 0) return;
		const int size = 2, left = 8, top = 8;
		int columns = 0, lines = 1, column = 0;
		for (const char *c = text; *c; c++)
		{
			if (*c == '\n') { lines++; column = 0; } else if (++column > columns) columns = column;
		}
		glViewport(0, 0, w, h);
		glDisable(GL_TEXTURE_2D);
		glEnable(GL_BLEND);
		glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
		glMatrixMode(GL_PROJECTION);
		glPushMatrix();
		glLoadIdentity();
		glOrtho(0, w, h, 0, -1, 1);
		glBegin(GL_QUADS);
		glColor4f(0, 0, 0, 0.65f);
		box(left - 4, top - 4, columns * 6 * size + 8, lines * 10 * size + 6);
		glColor4f(1, 1, 1, 1);
		int x = left, y = top;
		for (const char *c = text; *c; c++)
		{
			if (*c == '\n') { x = left; y += 10 * size; continue; }
			const unsigned char *shape = smartDetail::letter(*c);
			for (int i = 0; i < 5; i++)
				for (int j = 0; j < 8; j++)
					if (shape[i] >> j & 1) box(x + i * size, y + j * size, size, size);
			x += 6 * size;
		}
		glEnd();
		glPopMatrix();
		glMatrixMode(GL_MODELVIEW);
		glDisable(GL_BLEND);
	}
	static void box(int x, int y, int w, int h)
	{
		glVertex2i(x, y); glVertex2i(x + w, y); glVertex2i(x + w, y + h); glVertex2i(x, y + h);
	}

public:
	explicit smartWindow(int w = 800, int h = 600, const char *_title = "Smart CUDA", bool visible = true)
	{
		snprintf(title, sizeof(title), "%s", _title);
		if (openWindows() == 0 && !glfwInit())
		{
			const char *reason = NULL;
			glfwGetError(&reason);
			smartFail("cannot open a window: %s", reason ? reason : "no display");
		}
		openWindows()++;
		try
		{
			glfwDefaultWindowHints();
			glfwWindowHint(GLFW_VISIBLE, visible ? GLFW_TRUE : GLFW_FALSE);
			window = glfwCreateWindow(w, h, title, NULL, NULL);
			if (window == NULL)
			{
				const char *reason = NULL;
				glfwGetError(&reason);
				smartFail("cannot open a window: %s", reason ? reason : "unknown reason");
			}
			glfwMakeContextCurrent(window);
			glfwSetInputMode(window, GLFW_STICKY_KEYS, GLFW_TRUE); // short presses are not missed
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
	// low is the darkest color and high the brightest. without them, the smallest and largest values are used
	template <typename T, int location>
	void show(const smartMemory<T, location> &data, float low = NAN, float high = NAN, smartColors how = smartHeat)
	{
		typedef typename std::remove_const<T>::type Value;
		smartDetail::checkPicture(data);
		if constexpr (location == smartDevice)
		{
			smartDetail::Range range = smartDetail::rangeOf(data, low, high);
			present(data.sizeX(), data.sizeY(), data.device(), [&](const smartMemory<uchar4> &pixels) {
				smartLaunch(smartDetail::colorKernel<Value>, data.size(), data, pixels, range, how);
			});
		}
		else
		{
			smartOnDevice on(gpu >= 0 ? gpu : smartCurrentDevice());
			smartMemory<Value> onGpu;
			onGpu = data;
			show(onGpu, low, high, how);
		}
	}

	// before on the left and after on the right. drag the divider with the mouse.
	// without a range, each side uses its own smallest and largest values
	template <typename T>
	void compare(const smartMemory<T> &before, const smartMemory<T> &after, float low = NAN, float high = NAN, smartColors how = smartGray)
	{
		presentTwo(before, after, smartDetail::rangeOf(before, low, high), smartDetail::rangeOf(after, low, high), false, how);
	}

	// an effect in color on top of the data in gray. the smallest effect is transparent
	template <typename T>
	void overlay(const smartMemory<T> &data, const smartMemory<T> &effect)
	{
		presentTwo(data, effect, smartDetail::rangeOf(data, NAN, NAN), smartDetail::rangeOf(effect, NAN, NAN), true, smartGray);
	}

	// looks inside a pipeline, on top of its input. keys:
	//     left and right  another layer            space  divider or overlay
	//     D               switches the stage off   S      saves all layers to a new folder, snapshot_1, snapshot_2...
	template <typename T>
	void show(smartPipeline<T> &p, float low = NAN, float high = NAN)
	{
		int last = p.size();
		if (chosen < 0 || chosen > last) chosen = last;
		if (pressed(GLFW_KEY_RIGHT)) chosen = chosen == last ? 0 : chosen + 1;
		if (pressed(GLFW_KEY_LEFT)) chosen = chosen == 0 ? last : chosen - 1;
		if (pressed(GLFW_KEY_SPACE)) overlaid = !overlaid;
		if (pressed(GLFW_KEY_D) && chosen > 0) p.enable(p.name(chosen), !p.enabled(chosen));
		char note[64] = "";
		if (pressed(GLFW_KEY_S))
		{
			snprintf(note, sizeof(note), "snapshot_%d", ++snapshots);
			p.save(note, low, high);
			printf("saved %s\n", note);
		}
		char line[200];
		snprintf(line, sizeof(line), "%d/%d %s%s  %.2f ms of %.2f\n%s  %s", chosen, last, p.name(chosen), p.enabled(chosen) ? "" : " (off)",
			chosen == 0 ? 0.0f : p.milliseconds(chosen), p.milliseconds(), overlaid ? "overlay" : "input | layer", note);
		label(line);
		smartMemory<T> input = p.layer(0), layer = p.layer(chosen);
		presentTwo(input, layer, smartDetail::rangeOf(input, low, high), smartDetail::rangeOf(layer, low, high), overlaid, smartGray);
	}

	// text on top of the data, until it is changed. "" removes it
	void label(const char *_text) { snprintf(text, sizeof(text), "%s", _text); }

	// true once each time a key is pressed: pressed(GLFW_KEY_SPACE), pressed('A')
	bool pressed(int key)
	{
		if (key < 0 || key > GLFW_KEY_LAST) return false;
		bool now = glfwGetKey(window, key) == GLFW_PRESS, before = wasPressed[key];
		wasPressed[key] = now;
		return now && !before;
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

	// saves the colors last shown as a .png or .ppm picture, without the text
	void save(const char *path)
	{
		std::vector<uchar4> pixels = image();
		if (pixels.empty()) smartFail("nothing has been shown yet");
		smartDetail::savePixels(path, pixels.data(), nx, ny);
	}

	// the GPU that draws this window, or -1 if the data has to go through the CPU
	int device() const { return gpu; }
};
