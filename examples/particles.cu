// Balls that fall, collide and pile up. Only balls in the same or a neighbouring cell of a grid can touch,
// so sorting them by cell each step avoids comparing every ball with every other one.
//
//     particlesExample                 live. drag to turn, scroll to zoom. G tips the box, space pauses, R starts again
//     particlesExample 4000 pictures   runs 4000 steps without a window, checks the result and saves pictures to a folder
#include "smartCuda_lib/smartCuda_window.h"
#include "smartCuda_lib/smartCuda_algorithms.h"

const float radius = 0.02f, dt = 0.001f;                            // the box goes from -1 to 1
const float stiffness = 40000, damping = 50, friction = 25, gravity = 4;
const int side = 50;                                                // cells in each direction, as large as a ball
typedef unsigned long long Key;                                     // the cell in the high half, the number of the ball in the low half

smartAnywhere int cellOf(float x) { int c = (int)floorf((x + 1) / (2 * radius)); return c < 0 ? 0 : c >= side ? side - 1 : c; }

// the push on something at distance d from the other, with speed v compared to it, if they touch
smartAnywhere float3 push(float3 d, float3 v, float touch)
{
	float far = sqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
	if (far >= touch || far <= 0) return make_float3(0, 0, 0);
	float3 n = make_float3(d.x / far, d.y / far, d.z / far);
	float away = v.x * n.x + v.y * n.y + v.z * n.z, force = stiffness * (touch - far) - damping * away;
	return make_float3(n.x * force - friction * (v.x - n.x * away), n.y * force - friction * (v.y - n.y * away), n.z * force - friction * (v.z - n.z * away));
}
smartAnywhere float3 between(const float4 *balls, const float4 *speeds, int i, int j)
{
	const float4 a = balls[i], b = balls[j], v = speeds[i], w = speeds[j];
	return push(make_float3(a.x - b.x, a.y - b.y, a.z - b.z), make_float3(v.x - w.x, v.y - w.y, v.z - w.z), 2 * radius);
}
smartAnywhere void addTo(float3 &sum, float3 f) { sum.x += f.x; sum.y += f.y; sum.z += f.z; }

// all pushes on each ball by the others. first and last are the balls of each cell
smartCompute collide(smartView<float4> balls, smartView<float4> speeds, smartView<int> first, smartView<int> last, smartView<float4, smartWrite> forces)
{
	const int i = (int)smartX();
	if (i >= balls.size()) return;
	const int cx = cellOf(balls[i].x), cy = cellOf(balls[i].y), cz = cellOf(balls[i].z);
	float3 sum = make_float3(0, 0, 0);
	for (int z = cz - 1; z <= cz + 1; z++)
		for (int y = cy - 1; y <= cy + 1; y++)
			for (int x = cx - 1; x <= cx + 1; x++)
			{
				if (x < 0 || y < 0 || z < 0 || x >= side || y >= side || z >= side) continue;
				const int cell = x + side * (y + side * z);
				for (int j = first[cell]; j < last[cell]; j++)
					if (j != i) addTo(sum, between(balls.data(), speeds.data(), i, j));
			}
	forces[i] = make_float4(sum.x, sum.y, sum.z, 0);
}

// the same, with every ball. slow, to check the grid
smartCompute collideAll(smartView<float4> balls, smartView<float4> speeds, smartView<float4, smartWrite> forces)
{
	const int i = (int)smartX();
	if (i >= balls.size()) return;
	float3 sum = make_float3(0, 0, 0);
	for (int j = 0; j < balls.size(); j++) if (j != i) addTo(sum, between(balls.data(), speeds.data(), i, j));
	forces[i] = make_float4(sum.x, sum.y, sum.z, 0);
}

struct Balls
{
	smartSize n;
	smartMemory<float4> balls, speeds, newBalls, newSpeeds, forces; // the 4th number of a ball is its color
	smartMemory<Key> keys;
	smartMemory<int> first, last;
	float3 down = make_float3(0, -gravity, 0);

	explicit Balls(int nx, int ny, int nz) : n((smartSize)nx * ny * nz) // a block on the left side
	{
		std::vector<float4> start;
		unsigned int seed = 1;
		auto random = [&] { seed = seed * 1664525u + 1013904223u; return (seed >> 8) / 16777216.0f - 0.5f; };
		for (int k = 0; k < nz; k++) for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++)
			start.push_back(make_float4(-0.975f + 0.0445f * i + 0.003f * random(), -0.975f + 0.0445f * j + 0.003f * random(), -0.957f + 0.0445f * k + 0.003f * random(), (float)j / ny));
		balls = start;
		for (smartMemory<float4> *a : {&speeds, &newBalls, &newSpeeds, &forces}) *a = smartOwn<float4>(n);
		keys = smartOwn<Key>(n);
		first = smartOwn<int>(side * side * side);
		last = smartOwn<int>(side * side * side);
	}

	void sortByCell()
	{
		smartFor(i, n, balls, keys)
		{
			keys[i] = (Key)(cellOf(balls[i].x) + side * (cellOf(balls[i].y) + side * cellOf(balls[i].z))) << 32 | (Key)i;
		};
		smartSort(keys);
		smartFor(c, first.size(), first, last) { first[c] = last[c] = 0; };
		smartFor(i, n, keys, first, last, balls, speeds, newBalls, newSpeeds)
		{
			const int cell = (int)(keys[i] >> 32), from = (int)(keys[i] & 0xffffffff);
			if (i == 0 || (int)(keys[i - 1] >> 32) != cell) first[cell] = (int)i;
			if (i == keys.size() - 1 || (int)(keys[i + 1] >> 32) != cell) last[cell] = (int)i + 1;
			newBalls[i] = balls[from];
			newSpeeds[i] = speeds[from];
		};
		swap(balls, newBalls);
		swap(speeds, newSpeeds);
	}

	void step(int count)
	{
		const float3 g = down;
		for (int s = 0; s < count; s++)
		{
			sortByCell();
			smartLaunch(collide, n, balls, speeds, first, last, forces);
			smartFor(i, n, balls, speeds, forces)
			{
				float4 b = balls[i], v = speeds[i];
				float3 f = make_float3(forces[i].x + g.x, forces[i].y + g.y, forces[i].z + g.z), speed = make_float3(v.x, v.y, v.z);
				addTo(f, push(make_float3(b.x + 1, 0, 0), speed, radius)); // the six walls
				addTo(f, push(make_float3(b.x - 1, 0, 0), speed, radius));
				addTo(f, push(make_float3(0, b.y + 1, 0), speed, radius));
				addTo(f, push(make_float3(0, b.y - 1, 0), speed, radius));
				addTo(f, push(make_float3(0, 0, b.z + 1), speed, radius));
				addTo(f, push(make_float3(0, 0, b.z - 1), speed, radius));
				v.x += f.x * dt; v.y += f.y * dt; v.z += f.z * dt;
				b.x += v.x * dt; b.y += v.y * dt; b.z += v.z * dt;
				speeds[i] = v;
				balls[i] = b;
			};
		}
	}

	smartMemory<float> howFast() const
	{
		auto speed = smartOwn<float>(n);
		smartFor(i, n, speeds, speed) { speed[i] = sqrtf(speeds[i].x * speeds[i].x + speeds[i].y * speeds[i].y + speeds[i].z * speeds[i].z); };
		return speed;
	}
	smartMemory<float> colors() const
	{
		auto c = smartOwn<float>(n);
		smartFor(i, n, balls, c) { c[i] = balls[i].w; };
		return c;
	}

	bool check()
	{
		sortByCell();
		auto all = smartOwn<float4>(n);
		auto wrong = smartOwn<float>(n), outside = smartOwn<float>(n), speed = smartOwn<float>(n);
		smartLaunch(collide, n, balls, speeds, first, last, forces);
		smartLaunch(collideAll, n, balls, speeds, all);
		smartFor(i, n, all, forces, wrong, balls, speeds, outside, speed)
		{
			wrong[i] = fabsf(all[i].x - forces[i].x) + fabsf(all[i].y - forces[i].y) + fabsf(all[i].z - forces[i].z);
			outside[i] = fmaxf(fabsf(balls[i].x), fmaxf(fabsf(balls[i].y), fabsf(balls[i].z))) - 1;
			speed[i] = sqrtf(speeds[i].x * speeds[i].x + speeds[i].y * speeds[i].y + speeds[i].z * speeds[i].z);
		};
		smartStats w = smartMeasure(wrong), o = smartMeasure(outside), s = smartMeasure(speed), f = smartMeasure(smartBorrow(&all.data()->x, n * 4));
		printf("grid compared with all pairs: forces up to %.3g, largest difference %.2g. average speed %.2g. all balls in the box: %s\n",
			f.high, w.high, s.mean, o.high < 0 ? "yes" : "NO");
		return w.bad + o.bad + s.bad == 0 && w.high < 0.01 && o.high < 0;
	}
};

int main(int argc, char **argv)
try
{
#ifdef SMART_CUDA
	const int nx = 22, ny = 33, nz = 44;
#else
	const int nx = 11, ny = 22, nz = 44;
#endif
	Balls balls(nx, ny, nz);
	smartCamera camera;
	camera.pitch = 0.3f;

	if (argc > 1)
	{
		const int steps = atoi(argv[1]);
		double ms = 0;
		bool fine = true;
		for (int picture = 0; picture < 5; picture++)
		{
			smartTimer timer;
			if (picture > 0) balls.step(steps / 4);
			ms += timer.milliseconds();
			char path[1024];
			snprintf(path, sizeof(path), "%s/particles_%d.png", argc > 2 ? argv[2] : ".", picture);
			smartSave(smartDrawBalls(balls.balls, balls.colors(), 640, 560, camera, radius, 0, 1), path);
			fine = balls.check() && fine;
		}
		printf("%lld balls, %.3g ms for each step\n", (long long)balls.n, ms / (steps / 4 * 4 > 0 ? steps / 4 * 4 : 1));
		return fine ? 0 : 1;
	}

	smartWindow window(1400, 850, "Smart CUDA particles");
	smartPage page(3, 1);
	page[0].span(2).balls(balls.balls, balls.colors(), radius, "balls").camera = camera;
	page[2].title("How fast are they?").axes("speed", "balls").histogram(balls.howFast(), 50, "speeds");
	bool paused = false;
	int direction = 0;
	while (window.isOpen())
	{
		if (window.pressed(GLFW_KEY_SPACE)) paused = !paused;
		if (window.pressed(GLFW_KEY_R)) { balls = Balls(nx, ny, nz); direction = 0; }
		if (window.pressed(GLFW_KEY_G))
		{
			direction = (direction + 1) % 4;
			const float x[4] = {0, 1, 0, -1}, y[4] = {-1, 0, 1, 0};
			balls.down = make_float3(gravity * x[direction], gravity * y[direction], 0);
		}
		smartTimer timer;
		if (!paused) balls.step(5);
		char text[100];
		snprintf(text, sizeof(text), "%lld balls, %.1f ms for 5 steps", (long long)balls.n, timer.milliseconds());
		page[0].title(text);
		page.update("balls", balls.balls, balls.colors()).update("speeds", balls.howFast()); // they are in other arrays after each step
		window.show(page);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
