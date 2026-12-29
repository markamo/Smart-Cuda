// Computational fluid dynamics: flow around a cylinder, which leaves a trail of vortices.
//
//     cfdExample                       live. hold the left mouse button to draw obstacles, C removes them, space pauses
//     cfdExample 40000 wake.png        runs 40000 steps without a window and saves the last picture
//     cfdExample check                 compares two standard cases with published results
//
// The lattice Boltzmann method (D2Q9, BGK): each cell has 9 numbers, the amount of fluid that moves to each neighbour.
// Every step they move, and then mix a little. All lengths are in cells and all times in steps.
#include "smartCuda_lib/smartCuda_window.h"

// the 9 directions, the opposite of each, and how much of a fluid at rest goes there
smartAnywhere int stepX(int k) { const int c[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1}; return c[k]; }
smartAnywhere int stepY(int k) { const int c[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1}; return c[k]; }
smartAnywhere int opposite(int k) { const int o[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6}; return o[k]; }
smartAnywhere float share(int k) { return k == 0 ? 4 / 9.0f : k < 5 ? 1 / 9.0f : 1 / 36.0f; }

smartAnywhere float balanced(int k, float density, float vx, float vy)
{
	float along = 3 * (stepX(k) * vx + stepY(k) * vy);
	return share(k) * density * (1 + along + 0.5f * along * along - 1.5f * (vx * vx + vy * vy));
}

enum Case { CHANNEL, CAVITY }; // from left to right past obstacles, or a closed box with a moving lid
struct Setup { Case kind; float speed, mixing; };

// one step: collect what arrives from the neighbours, then mix
smartCompute stream(smartView<float> now, smartView<float, smartWrite> next, smartView<int> wall, Setup setup)
{
	const int i = (int)smartX(), j = (int)smartY(), w = (int)now.sizeX(), h = (int)now.sizeY();
	if (i >= w || j >= h) return;
	if (wall(i, j) || (setup.kind == CHANNEL && i == 0)) // walls rest, and new fluid comes in on the left
	{
		for (int k = 0; k < 9; k++) next(i, j, k) = balanced(k, 1, wall(i, j) ? 0 : setup.speed, 0);
		return;
	}
	const int from = setup.kind == CHANNEL && i == w - 1 ? i - 1 : i; // on the right it leaves: the same as one cell before
	float f[9], density = 0, vx = 0, vy = 0;
	for (int k = 0; k < 9; k++)
	{
		int x = from - stepX(k), y = j - stepY(k);
		if (setup.kind == CHANNEL) y = (y + h) % h; // what leaves at the top comes back at the bottom
		if (x < 0 || y < 0 || x >= w || y >= h || wall(x, y)) // back from the wall. the lid also drags it along
			f[k] = now(from, j, opposite(k)) + (y < 0 && setup.kind == CAVITY ? 6 * share(k) * stepX(k) * setup.speed : 0);
		else f[k] = now(x, y, k);
		density += f[k]; vx += f[k] * stepX(k); vy += f[k] * stepY(k);
	}
	vx /= density; vy /= density;

	// eddies smaller than a cell also slow the fluid down where it is sheared strongly (Smagorinsky). without this the numbers can explode
	float xx = 0, xy = 0, yy = 0;
	for (int k = 0; k < 9; k++)
	{
		const float off = f[k] - balanced(k, density, vx, vy);
		xx += off * stepX(k) * stepX(k); xy += off * stepX(k) * stepY(k); yy += off * stepY(k) * stepY(k);
	}
	const float slow = 1 / setup.mixing, eddies = 18 * sqrtf(2.0f) * 0.16f * 0.16f * sqrtf(xx * xx + 2 * xy * xy + yy * yy) / density;
	float mixing = 2 / (slow + sqrtf(slow * slow + eddies));
	// thicker fluid in the last 120 cells, so that vortices calm down before they leave
	const float exit = setup.kind == CHANNEL ? 1 - (w - 1 - i) / 120.0f : 0;
	if (exit > 0) mixing += (1 - mixing) * exit;
	for (int k = 0; k < 9; k++) next(i, j, k) = f[k] + mixing * (balanced(k, density, vx, vy) - f[k]);
}

smartCompute findSpeeds(smartView<float> now, smartView<float, smartWrite> vx, smartView<float, smartWrite> vy)
{
	smartSize i = smartX(), j = smartY();
	if (i >= vx.sizeX() || j >= vx.sizeY()) return;
	float density = 0, x = 0, y = 0;
	for (int k = 0; k < 9; k++) { float f = now(i, j, k); density += f; x += f * stepX(k); y += f * stepY(k); }
	vx(i, j) = x / density; vy(i, j) = y / density;
}

// red turns one way, blue the other
smartCompute paint(smartView<float> vx, smartView<float> vy, smartView<int> wall, smartView<uchar4, smartWrite> picture, float strength)
{
	smartSize i = smartX(), j = smartY(), w = vx.sizeX(), h = vx.sizeY();
	if (i >= w || j >= h) return;
	smartSize l = i > 0 ? i - 1 : i, r = i < w - 1 ? i + 1 : i, u = j > 0 ? j - 1 : j, d = j < h - 1 ? j + 1 : j;
	float turn = ((vy(r, j) - vy(l, j)) - (vx(i, d) - vx(i, u))) * strength, t = turn / sqrtf(1 + turn * turn);
	float red = t > 0 ? t : 0, blue = t < 0 ? -t : 0;
	picture(i, j) = wall(i, j) ? make_uchar4(120, 120, 120, 255)
		: make_uchar4((unsigned char)(15 + 240 * red), (unsigned char)(15 + 110 * (red * red + blue * blue)), (unsigned char)(25 + 230 * blue), 255);
}

struct Flow
{
	int w, h;
	Setup setup;
	smartMemory<float> now, next, vx, vy;
	smartMemory<int> wall;

	// reynolds = speed * size / viscosity
	Flow(Case kind, int _w, int _h, float speed, float size, float reynolds) : w(_w), h(_h)
	{
		const float viscosity = speed * size / reynolds;
		setup = Setup{kind, speed, 1 / (3 * viscosity + 0.5f)};
		now = smartOwn<float>(w, h, 9); next = smartOwn<float>(w, h, 9);
		vx = smartOwn<float>(w, h); vy = smartOwn<float>(w, h);
		wall = smartOwn<int>(w, h);
		begin();
	}
	void begin() // nvcc does not allow smartFor in a constructor
	{
		const float start = setup.kind == CHANNEL ? setup.speed : 0;
		smartFor2D(i, j, w, h, now)
		{
			const float push = 0.05f * start * sinf(j * 0.05f) * expf(-(float)i / 100); // not the same on both sides, or the trail starts late
			for (int k = 0; k < 9; k++) now(i, j, k) = balanced(k, 1, start, push);
		};
	}
	void block(float x, float y, float radius, int value = 1)
	{
		smartFor2D(i, j, w, h, wall) { if ((i - x) * (i - x) + (j - y) * (j - y) <= radius * radius) wall(i, j) = value; };
	}
	void step(int count)
	{
		for (int s = 0; s < count; s++)
		{
			smartLaunch(stream, {w, h}, now, next, wall, setup);
			swap(now, next);
		}
	}
	void draw(smartMemory<uchar4> &picture, float size)
	{
		smartLaunch(findSpeeds, {w, h}, now, vx, vy);
		smartLaunch(paint, {w, h}, vx, vy, wall, picture, size / setup.speed * 0.25f);
	}
};

// a square box with a moving lid at Reynolds 100. the sideways speed on the vertical middle line,
// compared with Ghia, Ghia and Shin, "High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method", 1982
static bool checkCavity()
{
	const int n = 128;
	Flow flow(CAVITY, n, n, 0.1f, n, 100);
	float last = 1;
	int steps = 0;
	for (; steps < 200000; steps += 5000) // until nothing changes
	{
		flow.step(5000);
		smartLaunch(findSpeeds, flow.vx.shape(), flow.now, flow.vx, flow.vy);
		const float middle = flow.vx.get(n / 2, n / 2);
		if (fabsf(middle - last) < 1e-6f) break;
		last = middle;
	}
	std::vector<float> vx = flow.vx.toVector();
	const float height[] = {0.0547f, 0.1016f, 0.1719f, 0.2813f, 0.4531f, 0.5f, 0.6172f, 0.7344f, 0.8516f, 0.9531f, 0.9766f};
	const float theirs[] = {-0.03717f, -0.06434f, -0.10150f, -0.15662f, -0.21090f, -0.20581f, -0.13641f, 0.00332f, 0.23151f, 0.68717f, 0.84123f};
	float worst = 0;
	printf("Box with a moving lid, Reynolds 100, %d x %d, %d steps\n  height   published   here\n", n, n, steps);
	for (int p = 0; p < 11; p++)
	{
		const float row = (1 - height[p]) * n - 0.5f; // row 0 is at the top
		const int j = (int)row;
		auto at = [&](int j) { return 0.5f * (vx[n / 2 - 1 + n * j] + vx[n / 2 + n * j]) / 0.1f; };
		const float ours = at(j) + (row - j) * (at(j + 1) - at(j));
		printf("  %.4f   %8.4f   %8.4f\n", height[p], theirs[p], ours);
		if (fabsf(ours - theirs[p]) > worst) worst = fabsf(ours - theirs[p]);
	}
	printf("  largest difference: %.2f %% of the speed of the lid\n\n", worst * 100);
	return worst < 0.01f;
}

// how often the cylinder sheds vortices, compared with experiments:
// 0.212 * (1 - 21.2 / Reynolds), from Roshko, "On the development of turbulent wakes from vortex streets", NACA TN 2913, 1953
static bool checkCylinder()
{
	const float size = 30, speed = 0.1f, reynolds = 150;
	Flow flow(CHANNEL, 720, 600, speed, size, reynolds);
	flow.block(180, 300, size / 2);
	flow.step(50000);
	const int every = 20;
	float before = 0;
	double first = -1, lastTime = 0;
	int turns = 0;
	for (int s = 0; s < 1200; s++) // counts how often the flow behind it changes from down to up
	{
		flow.step(every);
		smartLaunch(findSpeeds, flow.vx.shape(), flow.now, flow.vx, flow.vy);
		const float v = flow.vy.get(270, 300);
		if (s > 0 && before < 0 && v >= 0)
		{
			lastTime = (s - v / (v - before)) * every;
			if (first < 0) first = lastTime; else turns++;
		}
		before = v;
	}
	const double ours = turns > 0 ? turns / (lastTime - first) * size / speed : 0, theirs = 0.212 * (1 - 21.2 / reynolds);
	printf("Vortices behind a cylinder, Reynolds 150: %d of them on one side\n  frequency * size / speed: published %.3f, here %.3f: %.1f %% different\n",
		turns, theirs, ours, 100 * fabs(ours / theirs - 1));
	return fabs(ours / theirs - 1) < 0.08;
}

// a tall obstacle appears while the fluid moves, at different moments. the numbers must stay finite
static bool checkStable()
{
	Flow start(CHANNEL, 800, 300, 0.1f, 40, 200);
	start.block(160, 152, 20);
	start.step(20000);
	int lost = 0;
	for (int c = 0; c < 6; c++)
	{
		Flow flow(CHANNEL, 800, 300, 0.1f, 40, 200);
		flow.now = start.now;
		flow.wall = start.wall;
		start.step(170);
		for (int k = 0; k < 40; k++) { flow.block(375 + k * 0.6f, 94 + 2.6f * k, 6); flow.step(30); }
		flow.step(12000);
		smartLaunch(findSpeeds, flow.vx.shape(), flow.now, flow.vx, flow.vy);
		lost += smartMeasure(flow.vx).bad > 0;
	}
	printf("Obstacles drawn into the moving fluid: %d of 6 stay stable\n", 6 - lost);
	return lost == 0;
}

int main(int argc, char **argv)
try
{
	if (argc > 1 && strcmp(argv[1], "check") == 0)
	{
		const bool cavity = checkCavity(), cylinder = checkCylinder(), stable = checkStable();
		printf(cavity && cylinder && stable ? "all fine\n" : "NOT right\n");
		return cavity && cylinder && stable ? 0 : 1;
	}
	const int w = 800, h = 300;
	const float size = 40;
	Flow flow(CHANNEL, w, h, 0.1f, size, 200);
	flow.block(160, h / 2 + 2, size / 2);
	auto picture = smartOwn<uchar4>(w, h);

	if (argc > 1)
	{
		const int steps = atoi(argv[1]);
		smartTimer timer;
		flow.step(steps);
		const double ms = timer.milliseconds();
		flow.draw(picture, size);
		if (argc > 2) smartSave(picture, argv[2]);
		printf("%d x %d, %.3g ms for each step, %.0f million cells in a second\n", w, h, ms / steps, steps / ms * w * h / 1000);
		return smartMeasure(flow.vx).bad == 0 ? 0 : 1;
	}

	smartWindow window(1280, 860, "Smart CUDA flow");
	smartPage page(1, 2);
	page[0].title("Red turns one way, blue the other. Draw obstacles with the left button").picture(picture);
	std::vector<float> when, side; // the vortices leave on one side, then on the other
	page[1].title("The flow up and down behind the obstacle").axes("step", "speed").line(when, side, "speed");
	int steps = 0;
	bool paused = false;
	while (window.isOpen())
	{
		if (window.pressed(GLFW_KEY_SPACE)) paused = !paused;
		if (window.pressed(GLFW_KEY_C)) flow.wall = std::vector<int>(w * h, 0);
		smartSize i, j;
		if (page[0].mouse(i, j) && i > 20) flow.block((float)i, (float)j, 6);
		if (!paused) flow.step(30);
		flow.draw(picture, size);
		if (!paused)
		{
			when.push_back((float)(steps += 30));
			side.push_back(flow.vy.get(320, h / 2));
			if (when.size() > 1500) { when.erase(when.begin()); side.erase(side.begin()); }
		}
		page.update("speed", when, side);
		window.show(page);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
