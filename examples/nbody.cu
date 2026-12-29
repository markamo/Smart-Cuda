// Two galaxies collide. Every body pulls on every other one: 16 384 bodies are 268 million pulls for each step.
//
//     nbodyExample                     live. drag to turn, scroll to zoom. space pauses, R starts again
//     nbodyExample 3000 pictures       runs 3000 steps without a window, and saves pictures to a folder
//     nbodyExample benchmark           a normal loop, all CPU cores and the GPU, with the same code for the pull
#include "smartCuda_lib/smartCuda_window.h"
#include "smartCuda_lib/smartCuda_algorithms.h"

const float softness = 0.03f; // so that bodies very close to each other do not shoot away
const float dt = 0.002f;

// the pull of all bodies on one: x, y, z. the 4th number of a body is its mass, and of the result its potential energy
smartAnywhere float4 pull(const float4 *bodies, smartSize n, smartSize i)
{
	const float4 me = bodies[i];
	float ax = 0, ay = 0, az = 0, energy = 0;
	for (smartSize j = 0; j < n; j++)
	{
		if (j == i) continue; // its energy with itself would be so large that the small ones are rounded away
		const float4 other = bodies[j];
		float dx = other.x - me.x, dy = other.y - me.y, dz = other.z - me.z;
		float near = 1 / sqrtf(dx * dx + dy * dy + dz * dz + softness * softness);
		float strength = other.w * near * near * near;
		ax += dx * strength; ay += dy * strength; az += dz * strength;
		energy -= other.w * near;
	}
	return make_float4(ax, ay, az, energy * me.w);
}

smartCompute findPulls(smartView<float4> bodies, smartView<float4, smartWrite> pulls)
{
	smartSize i = smartX();
	if (i < bodies.size()) pulls[i] = pull(bodies.data(), bodies.size(), i);
}

struct Galaxies
{
	smartMemory<float4> bodies, speeds, pulls;
	smartMemory<float> galaxy; // which one a body comes from, for its color

	explicit Galaxies(int n)
	{
		std::vector<float4> b(n), v(n);
		std::vector<float> g(n);
		unsigned int seed = 1;
		auto random = [&] { seed = seed * 1664525u + 1013904223u; return (seed >> 8) / 16777216.0f; };
		for (int i = 0; i < n; i++)
		{
			const int which = i % 2;
			const float mass = which ? 0.6f : 1.0f, size = which ? 0.45f : 0.7f; // of the heavy center, and of the disk
			const float tilt = which ? 1.0f : 0.25f, side = which ? 1.0f : -0.6f;
			float x = 0, y = 0, z = 0, vx = 0, vy = 0, vz = 0;
			if (i >= 2) // the first body of each galaxy is its center
			{
				const float r = size * (0.12f + 0.88f * sqrtf(random())), angle = 6.2831853f * random();
				const float speed = sqrtf(mass * r * r / powf(r * r + softness * softness, 1.5f)); // stays on a circle
				const float flatX = r * cosf(angle), flatZ = r * sinf(angle), high = 0.02f * (random() - 0.5f);
				const float flatVx = -speed * sinf(angle), flatVz = speed * cosf(angle);
				x = flatX; y = flatZ * sinf(tilt) + high; z = flatZ * cosf(tilt);
				vx = flatVx; vy = flatVz * sinf(tilt); vz = flatVz * cosf(tilt);
			}
			b[i] = make_float4(x + side * 0.95f, y, z + side * 0.3f, i < 2 ? mass : 0.05f / n);
			v[i] = make_float4(vx - side * 0.55f, vy, vz + side * 0.32f, 0);
			g[i] = (float)which;
		}
		bodies = b; speeds = v; galaxy = g;
		pulls = smartOwn<float4>(n);
		smartLaunch(findPulls, n, bodies, pulls);
	}

	void step(int count)
	{
		const smartSize n = bodies.size();
		for (int s = 0; s < count; s++) // half a step of speed, a step of movement, half a step of speed
		{
			smartFor(i, n, bodies, speeds, pulls)
			{
				speeds[i].x += pulls[i].x * dt / 2; speeds[i].y += pulls[i].y * dt / 2; speeds[i].z += pulls[i].z * dt / 2;
				bodies[i].x += speeds[i].x * dt; bodies[i].y += speeds[i].y * dt; bodies[i].z += speeds[i].z * dt;
			};
			smartLaunch(findPulls, n, bodies, pulls);
			smartFor(i, n, speeds, pulls)
			{
				speeds[i].x += pulls[i].x * dt / 2; speeds[i].y += pulls[i].y * dt / 2; speeds[i].z += pulls[i].z * dt / 2;
			};
		}
	}

	// must stay the same: the check that the simulation is right
	double energy()
	{
		const smartSize n = bodies.size();
		auto each = smartOwn<double>(n);
		smartFor(i, n, bodies, speeds, pulls, each)
		{
			float4 v = speeds[i];
			each[i] = 0.5 * bodies[i].w * ((double)v.x * v.x + (double)v.y * v.y + (double)v.z * v.z) + 0.5 * pulls[i].w;
		};
		return smartSum(each);
	}
};

static int benchmark()
{
	const int n = 8192;
	Galaxies galaxies(n);
	std::vector<float4> bodies = galaxies.bodies.toVector(), one(n), all(n);

	smartBenchmark bench("n-body, one step with 8192 bodies", 5);
	bench.add("for, one core", [&] { for (int i = 0; i < n; i++) one[i] = pull(bodies.data(), n, i); });
	bench.add("smartForOn, all cores", [&] {
		const float4 *b = bodies.data();
		smartForOn(smartCores, i, n, all) { all[i] = pull(b, n, i); };
	});
	bench.add("smartLaunch", [&] { smartLaunch(findPulls, n, galaxies.bodies, galaxies.pulls); });
	bench.run();
	std::vector<float4> gpu = galaxies.pulls.toVector();
	bench.check(smartBorrow<smartHost>(&one[0].x, n * 4), smartBorrow<smartHost>(&all[0].x, n * 4), 1e-2);
	bench.check(smartBorrow<smartHost>(&one[0].x, n * 4), smartBorrow<smartHost>(&gpu[0].x, n * 4), 1e-2); // of pulls up to about 100
	bench.print();
	return bench.passed() ? 0 : 1;
}

int main(int argc, char **argv)
try
{
	if (argc > 1 && strcmp(argv[1], "benchmark") == 0) return benchmark();
	const int steps = argc > 1 ? atoi(argv[1]) : 0; // 0: until the window is closed
#ifdef SMART_CUDA
	const int n = 16384;
#else
	const int n = 4096;
#endif
	Galaxies galaxies(n);
	smartCamera camera;
	camera.radius = 1.3f;
	camera.pitch = 0.5f;

	if (steps > 0)
	{
		const char *folder = argc > 2 ? argv[2] : ".";
		const double before = galaxies.energy();
		smartTimer timer;
		for (int picture = 0; picture < 6; picture++)
		{
			if (picture > 0) galaxies.step(steps / 5);
			char path[1024];
			snprintf(path, sizeof(path), "%s/nbody_%d.png", folder, picture);
			smartSave(smartDrawPoints(galaxies.bodies, galaxies.galaxy, 640, 480, camera, 0.008f, 0.9f, 0, 1), path);
		}
		const double ms = timer.milliseconds() / (steps / 5 * 5 > 0 ? steps / 5 * 5 : 1), after = galaxies.energy();
		printf("%d bodies, %.3g ms for each step. energy before %.6f, after %.6f: changed by %.3f %%\n", n, ms, before, after, 100 * fabs(after / before - 1));
		return 0;
	}

	smartWindow window(1400, 800, "Smart CUDA n-body");
	smartPage page(3, 1);
	std::vector<float> step, change;
	page[0].span(2).points(galaxies.bodies, galaxies.galaxy, 0.008f, "galaxies").camera = camera;
	page[2].title("Is it right? The energy must stay").axes("step", "changed by (%)").line(step, change, "energy");
	const double start = galaxies.energy();
	bool paused = false;
	while (window.isOpen())
	{
		if (window.pressed(GLFW_KEY_SPACE)) paused = !paused;
		if (window.pressed(GLFW_KEY_R)) { galaxies = Galaxies(n); step.clear(); change.clear(); page.update("galaxies", galaxies.bodies, galaxies.galaxy); }
		smartTimer timer;
		if (!paused) galaxies.step(3);
		char text[100];
		snprintf(text, sizeof(text), "%d bodies, %.1f ms for 3 steps", n, timer.milliseconds());
		if (!paused)
		{
			step.push_back(step.empty() ? 3.0f : step.back() + 3);
			change.push_back((float)(100 * (galaxies.energy() / start - 1)));
			page[0].camera.yaw += 0.002f;
		}
		page[0].title(text);
		page.update("energy", step, change);
		window.show(page);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
