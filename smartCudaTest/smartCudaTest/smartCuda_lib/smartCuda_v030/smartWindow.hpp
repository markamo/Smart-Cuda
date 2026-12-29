/*
 *  SMART CUDA 0.3.0: live view of GPU data
 *
 *      smartWindow window(800, 800, "heat");
 *      while (window.isOpen()) { ...compute...; window.show(grid); }
 *
 *      window.showContours(heights);              // 2D, with lines between the levels
 *      window.showPoints(points);                 // 3D: drag to turn, scroll to zoom
 *      window.showVolume(density, smartVoxels);
 *      window.axes("x (mm)", "y (mm)");           // from now on, with numbers and a color bar
 *
 *  The window lends its graphics memory to CUDA, so data on the GPU that draws the screen is
 *  shown without going through the CPU. Data on another GPU or on the CPU is copied first.
 *
 *  Optional: needs GLFW and OpenGL. With CMake, link to smartCudaWindow.
 */

#pragma once

#include "smartPipeline.hpp"
#include "smartDraw.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <GL/gl.h>
#include <GLFW/glfw3.h>
#include <cstddef>
#ifdef __CUDACC__
#include "smartTarget_cuda_gl.hpp"
#else
#include "smartTarget_cpu_gl.hpp"
#endif

SMART_BEGIN

namespace smartDetail
{
	// both sides of a divider, or an effect on top of the data it came from
	struct Compose { Range base, effect; smartSize divider; bool overlay; smartColors colors; };

	template <typename T>
	smartCompute composeKernel(smartView<T> base, smartView<T> effect, smartView<uchar4, smartWrite> pixels, Compose how)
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

	// the same for two pictures
	template <typename Pixel> // always uchar4. a template, so that several files can include it
	smartCompute dividePictures(smartView<Pixel> before, smartView<Pixel> now, smartView<Pixel, smartWrite> out, smartSize divider)
	{
		const smartSize i = smartX(), j = smartY();
		if (i >= out.sizeX() || j >= out.sizeY()) return;
		out(i, j) = i == divider ? make_uchar4(255, 160, 0, 255) : i < divider ? before(i, j) : now(i, j);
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
	char text[1024] = "";                // drawn on top of the data
	bool wasPressed[GLFW_KEY_LAST + 1] = {};
	int chosen = -1;                       // the layer of a pipeline, -1 is the last one
	bool overlaid = false;                 // the view of a pipeline: divider or overlay
	bool everything = false;               // all layers of a pipeline at once?
	float divider = 0.5f;
	int snapshots = 0;
	int knob = 0;                          // the one that the arrow keys turn
	double turning = 0;                    // when its key repeats next
	const void *keptFrom = NULL;           // the pipeline whose settings are compared, NULL if none
	smartSettings kept;
	GenBuffers genBuffers = NULL;
	DeleteBuffers deleteBuffers = NULL;
	BindBuffer bindBuffer = NULL;
	BufferData bufferData = NULL;
	GLuint texture = 0, buffer = 0;
	smartDetail::SharedBuffer shared;      // the graphics memory that CUDA borrows
	int gpu = -1;                          // the GPU that draws this window, -1 if CUDA cannot share with it
	int nx = 0, ny = 0;                    // size of the picture
	int dataX = 0, dataY = 0;              // size of 2D data. contours have more pixels than elements
	bool solid = false;                    // is a 3D scene shown?
	smartDetail::Vector box = {1, 1, 1}, voxels = {0, 0, 0}; // half the size of the scene, and the elements of a volume
	smartDetail::Eye eye = {};
	smartMemory<unsigned int> light;       // for points
	smartMemory<unsigned long long> nearest; // for balls
	double scrolled = 0, dragX = 0, dragY = 0;
	bool dragging = false;
	struct Axes { bool on; char name[3][48]; float from[3], to[3]; } axis = {};
	struct Bar { bool on; smartDetail::Range range; smartColors colors; int levels; } bar = {};
	struct Mark { float x, y, z; char text[64]; };
	std::vector<Mark> marks;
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
		shared.release();
		if (buffer != 0) deleteBuffers(1, &buffer);
		if (texture != 0) glDeleteTextures(1, &texture);
		buffer = 0; texture = 0; nx = 0; ny = 0;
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
			shared.share(buffer);
		}
		nx = (int)x; ny = (int)y;
	}

	void drawContents(int w, int h)
	{
		if (w > 0 && h > 0)
		{
			// as large as possible, without changing the proportions
			const bool framed = axis.on && !solid && w > 260 && h > 160; // room for the numbers
			const int before = framed ? 70 : 0, after = framed && bar.on ? 100 : framed ? 20 : 0, above = framed ? 40 : 0, below = framed ? 48 : 0;
			const int fw = w - before - after, fh = h - above - below;
			double scale = (double)fw / nx < (double)fh / ny ? (double)fw / nx : (double)fh / ny;
			width = (int)(nx * scale + 0.5); height = (int)(ny * scale + 0.5);
			if (width < 1) width = 1;
			if (height < 1) height = 1;
			left = before + (fw - width) / 2; bottom = below + (fh - height) / 2;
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
			beginOverlay(w, h);
			if (axis.on && solid) drawBox();
			else if (framed) drawAxes(h);
			drawMarks(h);
			if (text[0] != 0) write(8, 8, text, true);
			endOverlay();
		}
	}

	void draw()
	{
		int w, h;
		glfwGetFramebufferSize(window, &w, &h);
		drawContents(w, h);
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
			uchar4 *pixels = (uchar4 *)shared.borrow();
			try
			{
				auto target = smartBorrow(pixels, x * y);
				if (device == gpu) paint(target);
				else target = colors; // from the other GPU
			}
			catch (...) { shared.giveBackAfterError(); throw; }
			shared.giveBack();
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
		show2D(base.sizeX(), base.sizeY());
		smartSize i, j;
		if (!overlay && mouse(i, j)) divider = (i + 0.5f) / dataX;
		smartDetail::Compose compose = {a, b, (smartSize)(divider * base.sizeX()), overlay, how};
		present(base.sizeX(), base.sizeY(), base.device(), [&](const smartMemory<uchar4> &pixels) {
			smartLaunch(smartDetail::composeKernel<typename std::remove_const<T>::type>, base.size(), base, effect, pixels, compose);
		});
	}

	// ---- for show(pipeline)

	template <typename T>
	bool turnKnobs(const smartPipeline<T> &p)
	{
		const auto &knobs = p.knobs();
		if (knobs.empty()) return false;
		if (pressed(GLFW_KEY_TAB)) knob++;
		knob %= (int)knobs.size();
		smartDetail::Knob &k = *knobs[knob];
		const double before = k.value, now = glfwGetTime();
		if (pressed(GLFW_KEY_R)) k.value = k.start;
		const bool up = pressed(GLFW_KEY_UP), down = pressed(GLFW_KEY_DOWN); // both have to be asked
		int direction = up ? 1 : down ? -1 : 0;
		if (direction != 0) turning = now + 0.4;
		else if (now >= turning && wasPressed[GLFW_KEY_UP] != wasPressed[GLFW_KEY_DOWN]) // held
		{
			direction = wasPressed[GLFW_KEY_UP] ? 1 : -1;
			turning = now + 0.04;
		}
		const bool far = glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
		k.value += direction * k.step * (far ? 10 : 1);
		if (k.value < k.low) k.value = k.low;
		if (k.value > k.high) k.value = k.high;
		return k.value != before;
	}
	// one line for each knob, or only for one
	template <typename T>
	std::string describeKnobs(const smartPipeline<T> &p, int only = -1) const
	{
		std::string all;
		const auto &knobs = p.knobs();
		for (int i = 0; i < (int)knobs.size() && i < 12; i++)
		{
			if (only >= 0 && i != only) continue;
			char line[80], bar[13] = "";
			const int full = (int)(10 * (knobs[i]->value - knobs[i]->low) / (knobs[i]->high - knobs[i]->low) + 0.5);
			for (int b = 0; b < 10; b++) bar[b] = b < full ? '#' : '-';
			snprintf(line, sizeof(line), "\n%c%-14.24s [%s] %.4g", i == knob ? '>' : ' ', knobs[i]->name.c_str(), bar, knobs[i]->value);
			all += line;
		}
		return all;
	}
	// kept on the left, now on the right, with the same colors. or the difference on top
	template <typename T>
	void showChange(const smartPipeline<T> &p, const smartChange &change, float low, float high)
	{
		if (p.isPicture(chosen))
		{
			smartMemory<uchar4> before = change.before->picture(), now = p.picture(chosen), here;
			if (now.sizeZ() * now.sizeW() > 1) { auto a = smartTiles(before), b = smartTiles(now); swap(before, a); swap(now, b); }
			smartOnDevice on(now.device());
			if (before.device() != now.device()) { here = before; swap(before, here); }
			smartSize i, j;
			if (dataX == now.sizeX() && mouse(i, j)) divider = (i + 0.5f) / dataX;
			auto both = smartOwn<uchar4>(now.sizeX(), now.sizeY());
			smartLaunch(smartDetail::dividePictures<uchar4>, both.shape(), before, now, both, (smartSize)(divider * now.sizeX()));
			show(both);
			return;
		}
		smartMemory<float> before = overlaid ? change.difference.borrow() : change.before->numbers(), now = p.numbers(chosen), here;
		smartOnDevice on(now.device());
		if (before.device() != now.device()) { here = before; swap(before, here); }
		if (now.sizeZ() * now.sizeW() > 1)
		{
			auto a = smartTiles(before), b = smartTiles(now);
			swap(before, a);
			swap(now, b);
		}
		smartDetail::Range range = smartDetail::rangeOf(now, low, high);
		if (overlaid)
		{
			const float largest = change.largest > 0 && change.largest < INFINITY ? (float)change.largest : 1;
			presentTwo(now, before, range, smartDetail::Range{0, largest}, true, smartGray);
			return;
		}
		const smartDetail::Range other = smartDetail::rangeOf(before, low, high);
		if (other.low < range.low) range.low = other.low;
		if (other.high > range.high) range.high = other.high;
		presentTwo(before, now, range, range, false, smartGray);
	}

	// text and lines, in pixels from the top left corner of the window
	static void beginOverlay(int w, int h)
	{
		glViewport(0, 0, w, h);
		glDisable(GL_TEXTURE_2D);
		glEnable(GL_BLEND);
		glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
		glMatrixMode(GL_PROJECTION);
		glPushMatrix();
		glLoadIdentity();
		glOrtho(0, w, h, 0, -1, 1);
	}
	static void endOverlay()
	{
		glPopMatrix();
		glMatrixMode(GL_MODELVIEW);
		glDisable(GL_BLEND);
	}
	static void line(float x0, float y0, float x1, float y1)
	{
		glBegin(GL_LINES);
		glVertex2f(x0 + 0.5f, y0 + 0.5f); glVertex2f(x1 + 0.5f, y1 + 0.5f);
		glEnd();
	}
	static void rectangle(int x, int y, int w, int h)
	{
		glVertex2i(x, y); glVertex2i(x + w, y); glVertex2i(x + w, y + h); glVertex2i(x, y + h);
	}
	enum { LETTER = 12, LINE = 20 }; // the space for a letter
	static int widthOf(const char *text) { return (int)strlen(text) * LETTER; }

	// white letters. \n starts a new line
	static void write(int x, int y, const char *text, bool onDark = false)
	{
		int columns = 0, lines = 1, column = 0;
		for (const char *c = text; *c; c++)
		{
			if (*c == '\n') { lines++; column = 0; } else if (++column > columns) columns = column;
		}
		glBegin(GL_QUADS);
		if (onDark)
		{
			glColor4f(0, 0, 0, 0.65f);
			rectangle(x - 4, y - 4, columns * LETTER + 8, lines * LINE + 6);
		}
		glColor4f(1, 1, 1, 1);
		const int start = x;
		for (const char *c = text; *c; c++)
		{
			if (*c == '\n') { x = start; y += LINE; continue; }
			const unsigned char *shape = smartDetail::letter(*c);
			for (int i = 0; i < 5; i++)
				for (int j = 0; j < 8; j++)
					if (shape[i] >> j & 1) rectangle(x + i * 2, y + j * 2, 2, 2);
			x += LETTER;
		}
		glEnd();
	}

	// calls each(value) for round numbers from low to high, or from high to low
	template <typename F> static void roundNumbers(double low, double high, int count, const F &each)
	{
		if (low > high) { double t = low; low = high; high = t; }
		if (!(high - low > 0) || !(high - low < 1e300)) { if (low == low) each(low); return; }
		double rough = (high - low) / (count < 1 ? 1 : count), step = pow(10, floor(log10(rough)));
		step *= rough / step > 5 ? 10 : rough / step > 2 ? 5 : rough / step > 1 ? 2 : 1;
		for (double k = ceil(low / step - 1e-9); k * step <= high + step * 1e-9; k++) each(k * step);
	}
	static void number(char *text, size_t size, double v) { snprintf(text, size, "%.4g", v == 0 ? 0.0 : v); }

	// around 2D data
	void drawAxes(int h)
	{
		const int top = h - bottom - height, right = left + width, under = h - bottom;
		char text[32];
		glColor4f(1, 1, 1, 0.8f);
		line((float)left - 1, (float)top - 1, (float)left - 1, (float)under);
		line((float)left - 1, (float)under, (float)right, (float)under);
		const float x0 = axis.from[0], x1 = axis.from[0] == axis.to[0] ? axis.from[0] + dataX : axis.to[0];
		const float y0 = axis.from[1], y1 = axis.from[1] == axis.to[1] ? axis.from[1] + dataY : axis.to[1];
		roundNumbers(x0, x1, width / 90, [&](double v) {
			int x = left + (int)((v - x0) / (x1 - x0) * width);
			number(text, sizeof(text), v);
			glColor4f(1, 1, 1, 0.8f);
			line((float)x, (float)under, (float)x, (float)under + 5);
			write(x - widthOf(text) / 2, under + 8, text);
		});
		roundNumbers(y0, y1, height / 60, [&](double v) {
			int y = top + (int)((v - y0) / (y1 - y0) * height);
			number(text, sizeof(text), v);
			glColor4f(1, 1, 1, 0.8f);
			line((float)left - 6, (float)y, (float)left - 1, (float)y);
			write(left - 8 - widthOf(text), y - 7, text);
		});
		write(left + (width - widthOf(axis.name[0])) / 2, under + 28, axis.name[0]);
		write(left > 60 ? left - 60 : 4, top - 32, axis.name[1]);
		if (!bar.on) return;

		const int at = right + 14, count = bar.levels > 0 ? bar.levels : 64;
		glBegin(GL_QUADS);
		for (int i = 0; i < count; i++)
		{
			uchar4 c = smartDetail::colorOf((i + 0.5f) / count, bar.colors);
			glColor4f(c.x / 255.0f, c.y / 255.0f, c.z / 255.0f, 1);
			int y1 = under - height * i / count, y0 = under - height * (i + 1) / count;
			rectangle(at, y0, 14, y1 - y0);
		}
		glEnd();
		const double low = bar.range.low, high = bar.range.high;
		roundNumbers(low, high, height / 60, [&](double v) {
			int y = under - (high > low ? (int)((v - low) / (high - low) * height) : 0);
			number(text, sizeof(text), v);
			glColor4f(1, 1, 1, 0.8f);
			line((float)at + 14, (float)y, (float)at + 18, (float)y);
			write(at + 21, y - 7, text);
		});
	}

	// from the scene to the window
	bool place(smartDetail::Vector p, float &x, float &y)
	{
		float depth;
		return eye.project(p, x, y, depth);
	}
	// around a 3D scene
	void drawBox()
	{
		using smartDetail::Vector;
		float x0, y0, x1, y1;
		auto corner = [&](int i) { return Vector{middle.x + (i & 1 ? box.x : -box.x), middle.y + (i & 2 ? box.y : -box.y), middle.z + (i & 4 ? box.z : -box.z)}; };
		int nearest = 0; // the corner closest to the viewer. its lines would be in front of the data, so they are fainter
		for (int i = 1; i < 8; i++)
			if (smartDetail::dot(corner(i) - eye.position, eye.forward) < smartDetail::dot(corner(nearest) - eye.position, eye.forward)) nearest = i;
		for (int i = 0; i < 8; i++)
			for (int bit = 1; bit < 8; bit *= 2)
			{
				if (i & bit || !place(corner(i), x0, y0) || !place(corner(i | bit), x1, y1)) continue;
				glColor4f(1, 1, 1, i == nearest || (i | bit) == nearest ? 0.12f : 0.4f);
				line(x0, y0, x1, y1);
			}
		// each name and its range, along a line at the bottom that is not in front of the data
		for (int a = 0; a < 3; a++)
		{
			const int bit = 1 << a;
			int start = -1;
			float lowest = -1e30f;
			for (int i = 0; i < 8; i++) // the line that is lowest in the window
			{
				if (i & bit || !place(corner(i), x0, y0) || !place(corner(i | bit), x1, y1)) continue;
				if (a == 1 ? -x0 - x1 > lowest : y0 + y1 > lowest) { lowest = a == 1 ? -x0 - x1 : y0 + y1; start = i; }
			}
			if (start < 0) continue;
			place(corner(start), x0, y0);
			place(corner(start | bit), x1, y1);
			const float size = a == 0 ? voxels.x : a == 1 ? voxels.y : voxels.z, half = a == 0 ? box.x : a == 1 ? box.y : box.z;
			const float center = a == 0 ? middle.x : a == 1 ? middle.y : middle.z;
			float low = size > 0 ? 0 : center - half, high = size > 0 ? size : center + half;
			if (axis.from[a] != axis.to[a]) { low = axis.from[a]; high = axis.to[a]; }
			char text[32];
			const int dy = a == 1 ? -7 : 8;
			auto put = [&](const char *t, float x, float y) { write((int)x - (a == 1 ? widthOf(t) + 8 : widthOf(t) / 2), (int)y + dy, t); };
			number(text, sizeof(text), low);
			put(text, x0 + (x1 - x0) * 0.08f, y0 + (y1 - y0) * 0.08f);
			number(text, sizeof(text), high);
			put(text, x0 + (x1 - x0) * 0.92f, y0 + (y1 - y0) * 0.92f);
			put(axis.name[a], (x0 + x1) / 2, (y0 + y1) / 2);
		}
	}

	// text next to a point of the data
	void drawMarks(int h)
	{
		for (const Mark &m : marks)
		{
			float x, y;
			if (solid)
			{
				smartDetail::Vector p = {m.x, m.y, m.z};
				if (voxels.x > 0) p = (p - voxels * 0.5f) * (box.x / (voxels.x * 0.5f)); // positions in elements
				if (!place(p, x, y)) continue;
			}
			else
			{
				if (dataX == 0 || m.x < 0 || m.y < 0 || m.x > dataX || m.y > dataY) continue;
				x = left + (m.x + 0.5f) / dataX * width;
				y = h - bottom - height + (m.y + 0.5f) / dataY * height;
			}
			if (ownColors && !solid) { write((int)x, (int)y - 7, m.text, true); continue; }
			glColor4f(1, 1, 1, 1);
			line(x - 4, y, x + 4, y);
			line(x, y - 4, x, y + 4);
			write((int)x + 10, (int)y - 7, m.text, true);
		}
	}

	// the size of the window, the camera turned by the mouse, and room for the light of points
	void prepareScene(smartSize &w, smartSize &h, const smartCamera &view)
	{
		int fw, fh;
		glfwGetFramebufferSize(window, &fw, &fh);
		w = fw < 1 ? 1 : fw; h = fh < 1 ? 1 : fh;
		eye = smartDetail::eyeOf(view, w, h);
		solid = true;
		bar.on = false;
	}
	void turnCamera()
	{
		double x, y;
		int w, h;
		glfwGetCursorPos(window, &x, &y);
		glfwGetWindowSize(window, &w, &h);
		const bool held = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
		if (held && dragging && h > 0)
		{
			camera.yaw -= (float)((x - dragX) * 4 / h);
			camera.pitch += (float)((y - dragY) * 4 / h);
			if (camera.pitch > 1.55f) camera.pitch = 1.55f;
			if (camera.pitch < -1.55f) camera.pitch = -1.55f;
		}
		dragging = held; dragX = x; dragY = y;
		camera.zoom *= (float)pow(1.1, scrolled);
		if (camera.zoom < 0.1f) camera.zoom = 0.1f;
		if (camera.zoom > 50) camera.zoom = 50;
		scrolled = 0;
	}
	void show2D(smartSize x, smartSize y) { dataX = (int)x; dataY = (int)y; solid = false; bar.on = false; ownColors = false; }
	bool ownColors = false; // show(picture): labels are text, without a cross at their place
	static void onScroll(GLFWwindow *w, double, double y) { ((smartWindow *)glfwGetWindowUserPointer(w))->scrolled += y; }
	smartDetail::Vector middle = {0, 0, 0}; // of the scene

	// points or balls. buffer has some numbers for each pixel, for the drawing
	template <typename P, int location, typename B, typename F>
	void showScene(const smartMemory<P, location> &points, const smartMemory<float, location> &values, smartMemory<B> &buffer, smartSize numbers,
		float radius, float brightness, float low, float high, const F &drawing)
	{
		smartDetail::checkPoints(points, values);
		smartDetail::withDevice(points, [&](const auto &p) {
			smartDetail::withDevice(values, [&](const auto &v) {
				const bool colored = v.size() > 0;
				smartDetail::PointStyle style = {radius, brightness, colored ? smartDetail::rangeOf(v, low, high) : smartDetail::Range{0, 1}, colored};
				smartSize w, h;
				turnCamera();
				prepareScene(w, h, camera);
				middle = {camera.x, camera.y, camera.z};
				box = {camera.radius, camera.radius, camera.radius};
				voxels = {0, 0, 0};
				if (buffer.size() != w * h * numbers || buffer.device() != p.device())
				{
					smartOnDevice on(p.device());
					auto fresh = smartOwn<B>(w * h * numbers);
					swap(buffer, fresh);
				}
				present(w, h, p.device(), [&](const smartMemory<uchar4> &pixels) { drawing(p, v, buffer, pixels, w, h, eye, style); });
			});
		});
	}

public:
	smartCamera camera; // for 3D. the mouse changes it, and so can you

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
			glfwSetWindowUserPointer(window, this);
			glfwSetScrollCallback(window, onScroll);
			glfwSwapInterval(visible ? 1 : 0); // follow the refresh rate of the screen
			load(genBuffers, "glGenBuffers");
			load(deleteBuffers, "glDeleteBuffers");
			load(bindBuffer, "glBindBuffer");
			load(bufferData, "glBufferData");

			gpu = smartDetail::windowDevice();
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
			show2D(data.sizeX(), data.sizeY());
			bar = Bar{true, range, how, 0};
			present(data.sizeX(), data.sizeY(), data.device(), [&](const smartMemory<uchar4> &pixels) {
				smartLaunch(smartDetail::colorKernel<Value>, data.size(), data, pixels, range, how);
			});
		}
		else if constexpr (location == smartUnified) show(smartDetail::asDevice(data), low, high, how);
		else
		{
			smartOnDevice on(gpu >= 0 ? gpu : smartCurrentDevice());
			smartMemory<Value> onGpu;
			onGpu = data;
			show(onGpu, low, high, how);
		}
	}

	// 2D data as a map, with a line between the levels
	template <typename T, int location>
	void showContours(const smartMemory<T, location> &data, int levels = 10, float low = NAN, float high = NAN, smartColors how = smartHeat)
	{
		smartDetail::checkPicture(data);
		smartDetail::checkLevels(levels);
		smartDetail::withDevice(data, [&](const auto &d) {
			typedef typename std::remove_const<T>::type Value;
			smartDetail::Range range = smartDetail::rangeOf(d, low, high);
			int fw, fh;
			glfwGetFramebufferSize(window, &fw, &fh);
			const double x = (double)d.sizeX(), y = (double)d.sizeY(), scale = fw / x < fh / y ? fw / x : fh / y; // about one pixel of the window each
			const smartSize w = x * scale < 1 ? 1 : (smartSize)(x * scale), h = y * scale < 1 ? 1 : (smartSize)(y * scale);
			show2D(d.sizeX(), d.sizeY());
			bar = Bar{true, range, how, levels};
			present(w, h, d.device(), [&](const smartMemory<uchar4> &pixels) {
				smartLaunch(smartDetail::contourKernel<Value>, {w, h}, d, pixels, (int)w, (int)h, range, levels, how);
			});
		});
	}

	// 3D points as small lights: float3 or float4 with x, y and z. drag to turn, scroll to zoom.
	// values, one for each point, choose the colors. radius is the size of a point in the scene.
	// the camera looks at a scene from -1 to 1. change camera.radius for a larger one
	template <typename P, int location>
	void showPoints(const smartMemory<P, location> &points, const smartMemory<float, location> &values, float radius = 0.01f, float brightness = 1, float low = NAN, float high = NAN)
	{
		showScene(points, values, light, 3, radius, brightness, low, high, [](const auto &...all) { smartDetail::drawPoints(all...); });
	}
	template <typename P, int location>
	void showPoints(const smartMemory<P, location> &points, float radius = 0.01f, float brightness = 1)
	{
		showPoints(points, smartMemory<float, location>(), radius, brightness);
	}

	// 3D points as solid balls, which hide what is behind them
	template <typename P, int location>
	void showBalls(const smartMemory<P, location> &points, const smartMemory<float, location> &values, float radius = 0.02f, float low = NAN, float high = NAN)
	{
		showScene(points, values, nearest, 1, radius, 1, low, high, [](const auto &...all) { smartDetail::drawBalls(all...); });
	}
	template <typename P, int location>
	void showBalls(const smartMemory<P, location> &points, float radius = 0.02f)
	{
		showBalls(points, smartMemory<float, location>(), radius);
	}

	// a finished picture, with your own colors
	template <int location>
	void show(const smartMemory<uchar4, location> &picture)
	{
		if (picture.size() == 0 || picture.sizeZ() > 1 || picture.sizeW() > 1) smartFail("this is not a picture");
		smartDetail::withDevice(picture, [&](const auto &p) {
			show2D(p.sizeX(), p.sizeY());
			ownColors = true;
			present(p.sizeX(), p.sizeY(), p.device(), [&](const smartMemory<uchar4> &pixels) { pixels.borrow() = p; });
		});
	}

	// 3D data: smartGlow, smartSurface or smartVoxels. without a level, it is halfway between low and high
	template <typename T, int location>
	void showVolume(const smartMemory<T, location> &data, smartVolumeStyle style = smartGlow, float level = NAN, float low = NAN, float high = NAN)
	{
		smartDetail::withDevice(data, [&](const auto &d) {
			smartDetail::VolumeStyle how = smartDetail::volumeStyle(d, style, level, low, high);
			smartSize w, h;
			turnCamera();
			smartCamera view = camera;
			view.x = view.y = view.z = 0;
			view.radius = 1;
			prepareScene(w, h, view);
			voxels = {(float)d.sizeX(), (float)d.sizeY(), (float)d.sizeZ()};
			float longest = voxels.x > voxels.y ? voxels.x : voxels.y;
			if (voxels.z > longest) longest = voxels.z;
			box = voxels * (1 / longest);
			middle = {0, 0, 0};
			present(w, h, d.device(), [&](const smartMemory<uchar4> &pixels) { smartDetail::drawVolume(d, pixels, w, h, view, how); });
		});
	}

	// names, numbers and a color bar around the data, from now on. without a range, the numbers are positions in the data.
	// for 2D, y0 is at the top, because row 0 is there
	void axes(const char *x, const char *y, float x0 = 0, float x1 = 0, float y0 = 0, float y1 = 0) { axes3D(x, y, "z", x0, x1, y0, y1); }
	void axes3D(const char *x, const char *y, const char *z, float x0 = 0, float x1 = 0, float y0 = 0, float y1 = 0, float z0 = 0, float z1 = 0)
	{
		const char *names[3] = {x, y, z};
		const float from[3] = {x0, y0, z0}, to[3] = {x1, y1, z1};
		for (int a = 0; a < 3; a++)
		{
			snprintf(axis.name[a], sizeof(axis.name[a]), "%s", names[a]);
			axis.from[a] = from[a]; axis.to[a] = to[a];
		}
		axis.on = true;
	}
	void noAxes() { axis.on = false; }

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
	//     A               all layers at once: click one to see it
	//     up and down     turn a knob, ten times as far with shift. tab: the next knob. R: back to its start
	//     V               the next version of the stage
	//     K               keeps the settings, and compares: kept on the left, now on the right. again: stops.
	//                     while it compares, the pipeline runs three times for each frame
	template <typename T>
	void show(smartPipeline<T> &p, float low = NAN, float high = NAN)
	{
		const int last = p.size();
		if (chosen < 0 || chosen > last) chosen = last;
		if (pressed(GLFW_KEY_A)) everything = !everything;
		if (pressed(GLFW_KEY_RIGHT)) chosen = chosen == last ? 0 : chosen + 1;
		if (pressed(GLFW_KEY_LEFT)) chosen = chosen == 0 ? last : chosen - 1;
		if (pressed(GLFW_KEY_SPACE)) overlaid = !overlaid;
		char note[64] = "";
		bool changed = turnKnobs(p);
		if (pressed(GLFW_KEY_V) && p.versions(chosen) > 1) { p.chooseVersion(p.name(chosen), (p.version(chosen) + 1) % p.versions(chosen)); changed = true; }
		if (pressed(GLFW_KEY_K))
		{
			if (keptFrom == &p) keptFrom = NULL;
			else { kept = p.settings(); keptFrom = &p; }
		}
		if (pressed(GLFW_KEY_D) && chosen > 0)
		{
			if (p.canDisable(chosen)) { p.enable(p.name(chosen), !p.enabled(chosen)); changed = true; }
			else printf("%s makes another shape or type than it reads, so it cannot be switched off\n", p.name(chosen));
		}
		if (changed) p.run(); // with the same inputs
		if (pressed(GLFW_KEY_S))
		{
			snprintf(note, sizeof(note), "snapshot_%d", ++snapshots);
			p.save(note, low, high);
			printf("saved %s\n", note);
		}
		if (everything) { showAll(p); return; }

		char line[sizeof(text)], shape[160] = "";
		const std::string knobText = describeKnobs(p);
		const std::string stage = std::string(p.name(chosen)) + (p.versions(chosen) > 1 ? std::string(" [") + p.versionName(chosen) + "]" : "") + (p.enabled(chosen) ? "" : " (off)");
		if (keptFrom == &p && (p.isNumber(chosen) || p.isPicture(chosen)))
		{
			smartChange change = p.compare(kept, chosen);
			snprintf(line, sizeof(line), "%d/%d %.100s\nkept %.2f ms %s now %.2f ms\n%.3g %% different, by %.3g at most%s", chosen, last, stage.c_str(),
				change.millisecondsBefore, overlaid ? "/" : "|", change.millisecondsNow, 100.0 * (double)change.different / (double)(change.count > 0 ? change.count : 1), change.largest, knobText.c_str());
			label(line);
			showChange(p, change, low, high);
			return;
		}
		auto describe = [&](bool same, smartSize x, smartSize y, smartSize z) {
			if (!same) snprintf(shape, sizeof(shape), "%lld x %lld x %lld", (long long)x, (long long)y, (long long)z);
			snprintf(line, sizeof(line), "%d/%d %.100s  %.2f ms of %.2f\n%s  %s%s", chosen, last, stage.c_str(),
				p.milliseconds(chosen), p.milliseconds(), !same ? shape : overlaid ? "overlay" : "input | layer", note, knobText.c_str());
			label(line);
		};
		if (p.isPicture(chosen))
		{
			auto picture = p.picture(chosen);
			describe(false, picture.sizeX(), picture.sizeY(), picture.sizeZ() * picture.sizeW());
			if (picture.sizeZ() * picture.sizeW() > 1) show(smartTiles(picture));
			else show(picture);
			return;
		}
		if (!p.isNumber(chosen)) // for example float2
		{
			snprintf(line, sizeof(line), "%d/%d %.60s  %.2f ms\nthis type cannot be shown", chosen, last, p.name(chosen), p.milliseconds(chosen));
			label(line);
			auto nothing = smartOwn<float>(1);
			show(nothing, 0, 1, smartGray);
			return;
		}
		smartMemory<float> layer = p.numbers(chosen), input;
		if (chosen > 0 && p.isNumber(0)) input = p.numbers(0);
		const bool alone = chosen > 0 && input.size() == 0; // the input is a picture
		const smartMemory<float> &base = chosen == 0 ? layer : input;
		const bool same = !alone && base.sizeX() == layer.sizeX() && base.sizeY() == layer.sizeY() && base.sizeZ() * base.sizeW() * layer.sizeZ() * layer.sizeW() == 1 && base.device() == layer.device();
		describe(same, layer.sizeX(), layer.sizeY(), layer.sizeZ() * layer.sizeW());
		if (!same) // nothing to compare with
		{
			if (layer.sizeZ() * layer.sizeW() > 1) show(smartTiles(layer), low, high, smartGray);
			else show(layer, low, high, smartGray);
			return;
		}
		presentTwo(base, layer, smartDetail::rangeOf(base, low, high), smartDetail::rangeOf(layer, low, high), overlaid, smartGray);
	}

	// all layers of a pipeline at once, with their names and times. a click chooses the one for show(p)
	template <typename T>
	void showAll(smartPipeline<T> &p)
	{
		int w, h;
		glfwGetFramebufferSize(window, &w, &h);
		if (w < 64 || h < 64) return;
		const smartDetail::Overview places = p.placesFor(w, h);
		std::vector<Mark> mine; // the labels of the user come back after this
		std::swap(mine, marks);
		char all[sizeof(text)];
		snprintf(all, sizeof(all), "%s", text);
		text[0] = 0;
		for (int i = 0; i <= p.size(); i++)
		{
			char title[64], time[24] = "";
			if (i > 0 && p.enabled(i) && !p.reads(i).empty()) snprintf(time, sizeof(time), " %.2f ms", p.milliseconds(i));
			const int room = (places.w - 16) / LETTER - (int)strlen(time); // letters
			snprintf(title, sizeof(title), "%.*s%s", room > 36 ? 36 : room > 0 ? room : 0, (std::string(p.name(i)) + (p.enabled(i) ? "" : " (off)")).c_str(), time);
			label((float)places.x(i), (float)places.y(i) + 13, title);
		}
		if (!p.knobs().empty()) label(4, (float)h - 14, describeKnobs(p, knob).c_str() + 1);
		smartSize i, j;
		const bool clicked = mouse(i, j) && dataX == w && dataY == h;
		if (clicked)
		{
			const int which = (int)(i / places.w + places.columns * (j / places.h));
			if (which <= p.size() && i / places.w < places.columns) chosen = which;
		}
		show(p.overview(w, h));
		std::swap(mine, marks);
		snprintf(text, sizeof(text), "%s", all);
		if (clicked) everything = false;
	}

	// text on top of the data, until it is changed. "" removes it
	void label(const char *_text) { snprintf(text, sizeof(text), "%s", _text); }

	// text at a position in the data, or in the scene of showPoints, with a small cross there. stays until clearLabels().
	// on a picture with your own colors, it is only text
	void label(float x, float y, const char *_text) { label(x, y, 0, _text); }
	void label(float x, float y, float z, const char *_text)
	{
		Mark m = {x, y, z, ""};
		snprintf(m.text, sizeof(m.text), "%s", _text);
		marks.push_back(m);
	}
	void clearLabels() { marks.clear(); }

	// how far the mouse wheel was turned since the last call, for 2D. in 3D it zooms
	double scroll() { double s = scrolled; scrolled = 0; return s; }

	// true once each time a key is pressed: pressed(GLFW_KEY_SPACE), pressed('A')
	bool pressed(int key)
	{
		if (key < 0 || key > GLFW_KEY_LAST) return false;
		bool now = glfwGetKey(window, key) == GLFW_PRESS, before = wasPressed[key];
		wasPressed[key] = now;
		return now && !before;
	}

	// true as long as a key is down: held(GLFW_KEY_LEFT_SHIFT), held('W')
	bool held(int key) const { return key >= 0 && key <= GLFW_KEY_LAST && glfwGetKey(window, key) == GLFW_PRESS; }

	// true while the left mouse button is held over the data, with the position in the data.
	// or another button: GLFW_MOUSE_BUTTON_RIGHT. -1: always, for what is under the mouse
	bool mouse(smartSize &i, smartSize &j, int button = GLFW_MOUSE_BUTTON_LEFT)
	{
		if (nx == 0 || solid || (button >= 0 && glfwGetMouseButton(window, button) != GLFW_PRESS)) return false;
		double x, y;
		int w, h, fw, fh;
		glfwGetCursorPos(window, &x, &y);
		glfwGetWindowSize(window, &w, &h);
		glfwGetFramebufferSize(window, &fw, &fh);
		if (w == 0 || h == 0) return false;
		x = (x * fw / w - left) / width;
		y = (y * fh / h - (fh - bottom - height)) / height;
		if (x < 0 || x >= 1 || y < 0 || y >= 1) return false;
		i = (smartSize)(x * dataX); j = (smartSize)(y * dataY);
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

	// saves the whole window, with the axes and the text
	void saveWindow(const char *path)
	{
		if (nx == 0) smartFail("nothing has been shown yet");
		glfwMakeContextCurrent(window);
		int w, h;
		glfwGetFramebufferSize(window, &w, &h);
		glBindTexture(GL_TEXTURE_2D, texture);
		drawContents(w, h);
		std::vector<uchar4> upsideDown((size_t)w * h), pixels((size_t)w * h);
		glPixelStorei(GL_PACK_ALIGNMENT, 1);
		glReadBuffer(GL_BACK);
		glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, upsideDown.data());
		for (int y = 0; y < h; y++) memcpy(&pixels[(size_t)y * w], &upsideDown[(size_t)(h - 1 - y) * w], (size_t)w * sizeof(uchar4));
		smartDetail::savePixels(path, pixels.data(), w, h);
	}

	// saves the colors last shown as a .png or .ppm picture, without the text
	void savePicture(const char *path)
	{
		std::vector<uchar4> pixels = image();
		if (pixels.empty()) smartFail("nothing has been shown yet");
		smartDetail::savePixels(path, pixels.data(), nx, ny);
	}

	// the GPU that draws this window, or -1 if the data has to go through the CPU
	int device() const { return gpu; }
};

SMART_END
