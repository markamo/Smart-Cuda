// A fluid that you can stir. Hold the left mouse button and move.
//
//     fluidExample                     live. space pauses, C clears, Escape closes
//     fluidExample 600 fluid.png       runs 600 steps without a window, checks the solver and saves the last picture
//
// The method is Jos Stam's "Stable Fluids": move everything along with the flow, then remove what flows into or out of a cell.
#include "smartCuda_lib/smartCuda_window.h"

// the value between the elements. outside is the same as at the edge
smartAnywhere float at(const float *a, int w, int h, float x, float y)
{
	x = x < 0 ? 0 : x > w - 1 ? (float)(w - 1) : x;
	y = y < 0 ? 0 : y > h - 1 ? (float)(h - 1) : y;
	int i = (int)x, j = (int)y, right = i + 1 < w ? i + 1 : i, below = j + 1 < h ? j + 1 : j;
	float u = x - i, v = y - j;
	return (1 - v) * ((1 - u) * a[i + w * j] + u * a[right + w * j]) + v * ((1 - u) * a[i + w * below] + u * a[right + w * below]);
}

// vx is the flow through the right side of each cell, vy through its lower side. this is the flow at any place
smartAnywhere float2 flowAt(const float *vx, const float *vy, int w, int h, float x, float y)
{
	return make_float2(at(vx, w, h, x - 0.5f, y), at(vy, w, h, x, y - 0.5f));
}

struct Fluid
{
	int w, h;
	smartMemory<float> vx, vy, newX, newY, pressure, extra; // extra: how much more flows out of a cell than into it
	smartMemory<float> ink[3], newInk;                                   // red, green and blue

	Fluid(int _w, int _h) : w(_w), h(_h)
	{
		for (smartMemory<float> *a : {&vx, &vy, &newX, &newY, &pressure, &extra, &ink[0], &ink[1], &ink[2], &newInk}) *a = smartOwn<float>(w, h);
	}

	// pushes the fluid at x, y, and adds ink
	void stir(float x, float y, float pushX, float pushY, float3 color)
	{
		const float size = w / 45.0f;
		auto &red = ink[0], &green = ink[1], &blue = ink[2];
		smartFor2D(i, j, w, h, vx, vy, red, green, blue)
		{
			float dx = i - x, dy = j - y, near = expf(-(dx * dx + dy * dy) / (size * size));
			if (i < vx.sizeX() - 1) vx(i, j) += near * pushX; // nothing goes through the walls
			if (j < vx.sizeY() - 1) vy(i, j) += near * pushY;
			red(i, j) += near * color.x; green(i, j) += near * color.y; blue(i, j) += near * color.z;
		};
	}

	void findExtra()
	{
		smartFor2D(i, j, w, h, vx, vy, extra)
		{
			extra(i, j) = vx(i, j) - (i > 0 ? vx(i - 1, j) : 0) + vy(i, j) - (j > 0 ? vy(i, j - 1) : 0);
		};
	}

	// finds the pressure that stops cells from filling up or running empty, and lets it push the fluid.
	// the cells are done like the fields of a chess board: a black one only needs white neighbours, so all black ones can be done
	// at the same time, in the same array. each goes further than needed (between 1 and 2 times), which takes far fewer rounds
	void removeExtra(int rounds, float further = 1.7f)
	{
		findExtra();
		for (int r = 0; r < rounds * 2; r++)
		{
			const int color = r % 2;
			smartFor2D(i, j, w, h, pressure, extra)
			{
				if ((i + j) % 2 != color) return;
				float sum = 0;
				int count = 0;
				if (i > 0) { sum += pressure(i - 1, j); count++; }
				if (j > 0) { sum += pressure(i, j - 1); count++; }
				if (i < pressure.sizeX() - 1) { sum += pressure(i + 1, j); count++; }
				if (j < pressure.sizeY() - 1) { sum += pressure(i, j + 1); count++; }
				pressure(i, j) += further * ((sum - extra(i, j)) / count - pressure(i, j));
			};
		}
		smartFor2D(i, j, w, h, vx, vy, pressure)
		{
			if (i < vx.sizeX() - 1) vx(i, j) -= pressure(i + 1, j) - pressure(i, j);
			if (j < vx.sizeY() - 1) vy(i, j) -= pressure(i, j + 1) - pressure(i, j);
		};
	}

	void step()
	{
		// each place gets what was upstream one step ago
		smartFor2D(i, j, w, h, vx, vy, newX, newY)
		{
			const int w = (int)vx.sizeX(), h = (int)vx.sizeY();
			float2 a = flowAt(vx.data(), vy.data(), w, h, i + 0.5f, (float)j), b = flowAt(vx.data(), vy.data(), w, h, (float)i, j + 0.5f);
			newX(i, j) = i < w - 1 ? 0.9995f * at(vx.data(), w, h, i - a.x, j - a.y) : 0;
			newY(i, j) = j < h - 1 ? 0.9995f * at(vy.data(), w, h, i - b.x, j - b.y) : 0;
		};
		swap(vx, newX);
		swap(vy, newY);
		removeExtra(40);
		for (smartMemory<float> &color : ink)
		{
			smartFor2D(i, j, w, h, vx, vy, color, newInk)
			{
				const int w = (int)vx.sizeX(), h = (int)vx.sizeY();
				float2 flow = flowAt(vx.data(), vy.data(), w, h, (float)i, (float)j);
				newInk(i, j) = 0.998f * at(color.data(), w, h, i - flow.x, j - flow.y);
			};
			swap(color, newInk);
		}
	}

	void draw(smartMemory<uchar4> &picture)
	{
		auto &red = ink[0], &green = ink[1], &blue = ink[2];
		smartFor2D(i, j, w, h, red, green, blue, picture)
		{
			picture(i, j) = make_uchar4((unsigned char)(255 * (1 - expf(-red(i, j)))), (unsigned char)(255 * (1 - expf(-green(i, j)))),
				(unsigned char)(255 * (1 - expf(-blue(i, j)))), 255);
		};
	}

	double worstExtra()
	{
		findExtra();
		smartStats s = smartMeasure(extra);
		return s.bad ? NAN : fabs(s.low) > s.high ? fabs(s.low) : s.high;
	}
};

static float3 rainbow(float t) { return make_float3(0.15f + 0.15f * cosf(t), 0.15f + 0.15f * cosf(t + 2.1f), 0.15f + 0.15f * cosf(t + 4.2f)); }

// two moving nozzles, so that there is something to see from the start
static void nozzles(Fluid &fluid, int step)
{
	const float t = step * 0.01f, w = (float)fluid.w, h = (float)fluid.h;
	fluid.stir(w * 0.12f, h * (0.5f + 0.25f * sinf(t)), 0.35f, 0.1f * cosf(3 * t), rainbow(t));
	fluid.stir(w * 0.88f, h * (0.5f - 0.25f * sinf(t * 1.3f)), -0.35f, 0.1f * sinf(2 * t), rainbow(t + 3));
}

int main(int argc, char **argv)
try
{
#ifdef SMART_CUDA
	const int w = 768, h = 512;
#else
	const int w = 384, h = 256;
#endif
	Fluid fluid(w, h);
	auto picture = smartOwn<uchar4>(w, h);

	if (argc > 1)
	{
		const int steps = atoi(argv[1]);
		smartTimer timer;
		for (int s = 0; s < steps; s++) { nozzles(fluid, s); fluid.step(); }
		const double ms = timer.milliseconds() / (steps > 0 ? steps : 1);
		fluid.draw(picture);
		if (argc > 2) smartSave(picture, argv[2]);

		// check: water cannot be squeezed, so with enough rounds no cell may gain or lose any
		const double left = fluid.worstExtra();
		nozzles(fluid, steps);
		const double before = fluid.worstExtra();
		fluid.pressure = std::vector<float>(w * h, 0.0f);
		fluid.removeExtra(5 * w, 2 / (1 + sinf(3.14159f / w)));
		const double after = fluid.worstExtra();
		printf("%d x %d, %.3g ms for each step. most gained or lost by a cell: %.2g after a step, %.2g when stirred, %.2g with %d rounds\n", w, h, ms, left, before, after, 5 * w);
		return after < before * 0.01 ? 0 : 1; // what is left is the rounding of float
	}

	smartWindow window(1152, 768, "Smart CUDA fluid");
	smartPage page;
	page[0].picture(picture);
	smartSize i, j, lastI = 0, lastJ = 0;
	bool held = false, paused = false;
	for (int step = 0; window.isOpen();)
	{
		if (window.pressed(GLFW_KEY_SPACE)) paused = !paused;
		if (window.pressed(GLFW_KEY_C)) fluid = Fluid(w, h);
		const bool now = page[0].mouse(i, j);
		if (now && held) fluid.stir((float)i, (float)j, 0.6f * (i - lastI), 0.6f * (j - lastJ), rainbow(step * 0.03f));
		held = now; lastI = i; lastJ = j;
		if (!paused) { nozzles(fluid, step++); fluid.step(); }
		fluid.draw(picture);
		window.show(page);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
