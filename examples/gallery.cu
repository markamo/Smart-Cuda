// Ready-made charts, maps and 3D views, composed on one page with several views. Nothing here is real data.
//
//     galleryExample                   live. click on a title with > to see more of it. backspace goes back, H shows all keys
//     galleryExample pictures          saves all views to a folder, without a window
#include "smartCuda_lib/smartCuda_window.h"

// two random numbers with a bell curve, for each k
smartAnywhere float2 randomPair(smartSize k)
{
	unsigned long long v = (k + 1) * 0x9E3779B97F4A7C15ull;
	v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
	v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
	v ^= v >> 31;
	const float far = sqrtf(-2 * logf(((v >> 40) + 1) / 16777217.0f)), turn = 6.2831853f * ((v & 0xFFFFFF) / 16777216.0f);
	return make_float2(far * cosf(turn), far * sinf(turn));
}

// ---- 1. charts

struct Charts
{
	smartMemory<float> day = smartOwn<float>(200), flow = smartOwn<float>(200), model = smartOwn<float>(200), low = smartOwn<float>(200), high = smartOwn<float>(200);
	smartMemory<float> x = smartOwn<float>(1000000), y = smartOwn<float>(1000000);
	smartPage &page;

	explicit Charts(smartPage &all) : page(all.view("charts", 3, 2)) { make(); }
	void make() // nvcc allows no smartFor in a constructor
	{
		smartFor(i, 200, day, flow, model, low, high)
		{
			day[i] = (float)i;
			model[i] = 12 + 60 * expf(-(i - 60) * (i - 60) / 300.0f) + 35 * expf(-(i - 130) * (i - 130) / 500.0f);
			low[i] = model[i] * 0.85f - 1; high[i] = model[i] * 1.15f + 1;
			flow[i] = model[i] * (1 + 0.08f * randomPair(i).x);
		};
		const smartSize n = x.size();
		smartFor(i, n, x, y) { const float2 r = randomPair(i); x[i] = r.x + (i % 3 == 0 ? 3 : 0); y[i] = 0.6f * r.x + 0.7f * r.y; };

		page[0].span(2).title("Flow in a river").axes("day", "flow (m3/s)").band(day, low, high, "uncertain").line(day, model, "model").scatter(day, flow, "measured").level(60, "flood");
		page[2].title("Rain in each season").bars(std::vector<float>{180, 420, 260, 90}, {"spring", "summer", "fall", "winter"}, "2025").bars(std::vector<float>{210, 380, 300, 60}, {}, "2026").axes("", "mm");
		page[3].title("Measured and computed").axes("model", "measured").scatter(model, flow, day).equal();
		page[4].title("A million points").scatter(x, y);
		page[5].title("Their x").histogram(x, 80).axes("x", "how many");
	}
};

// ---- 2. a volume. a head from ellipsoids, like those used to test scanners

struct Ellipsoid { float x, y, z, a, b, c, value; };
smartAnywhere float headAt(float x, float y, float z)
{
	const Ellipsoid parts[] = {{0, 0, 0, 0.70f, 0.86f, 0.80f, 0.95f}, {0, 0, 0, 0.64f, 0.80f, 0.74f, 0.45f}, {0.2f, 0.05f, 0, 0.11f, 0.30f, 0.22f, 0.12f}, {-0.2f, 0.05f, 0, 0.13f, 0.34f, 0.26f, 0.12f},
		{0, 0.42f, 0.1f, 0.2f, 0.18f, 0.25f, 0.6f}, {0.28f, -0.3f, 0.3f, 0.08f, 0.09f, 0.08f, 0.8f}, {0, 0.02f, 0.80f, 0.12f, 0.16f, 0.13f, 0.7f}};
	float value = 0;
	for (const Ellipsoid &e : parts)
		if ((x - e.x) * (x - e.x) / (e.a * e.a) + (y - e.y) * (y - e.y) / (e.b * e.b) + (z - e.z) * (z - e.z) / (e.c * e.c) < 1) value = e.value;
	return value;
}
struct Scan
{
#ifdef SMART_CUDA
	static const int n = 192;
#else
	static const int n = 64;
#endif
	smartMemory<float> head = smartOwn<float>(n, n, n);
	smartPage &page;

	explicit Scan(smartPage &all) : page(all.view("scan", 2, 2)) { make(); }
	void make()
	{
		const int size = n;
		smartFor3D(i, j, k, size, size, size, head)
		{
			head(i, j, k) = headAt((i + 0.5f) / size * 2 - 1, (j + 0.5f) / size * 2 - 1, (k + 0.5f) / size * 2 - 1);
			if (head(i, j, k) > 0) head(i, j, k) += 0.02f * randomPair(i + size * (j + (smartSize)size * k)).x;
		};
		page.explore(head, 0.3f);
	}
};

// ---- 3. land, on the ground and below it

struct Land
{
	static const int w = 320, h = 240;
	smartMemory<float> land = smartOwn<float>(w, h), lake = smartOwn<float>(w, h), table = smartOwn<float>(w, h), clay = smartOwn<float>(w, h), rock = smartOwn<float>(w, h);
	smartMemory<float> depth = smartOwn<float>(w, h), below = smartOwn<float>(w);
	smartMemory<float> ground = smartOwn<float>(w), level = smartOwn<float>(w);
	smartPage &page;
	float time = 0;

	explicit Land(smartPage &all) : page(all.view("land", 2, 2)) { make(); }
	void make()
	{
		const int across = w, down = h;
		smartFor2D(i, j, across, down, land, clay, rock)
		{
			const float x = i * 0.025f, y = j * 0.025f;
			land(i, j) = 40 + 16 * sinf(x + 0.5f * y + 0.8f) * cosf(y * 0.8f - 0.3f) + 5 * sinf(2.3f * x + 1.1f * y) * sinf(1.9f * y - 0.7f * x) + 1.5f * sinf(5.1f * x - 2.2f * y) * cosf(4.3f * y + 1.7f * x);
			clay(i, j) = 14 + 4 * sinf(x * 0.9f + 1) + 2 * cosf(y); rock(i, j) = 2 + 5 * cosf(0.6f * x + 0.8f * y);
		};
		next(0);
		page[0].title("The land").terrain(land).water(lake);
		page[1].title("Below ground").terrain(land).water(lake).groundwater(table).below(clay).below(rock).cut();
		page[2].title("How deep is the water table?").image(depth);
		page[3].title("Along the middle").axes("x", "height (m)").line(ground, "ground").line(level, "water table");
	}
	void next(float seconds) // the lake and the water table rise and fall
	{
		time += seconds;
		const int across = w, down = h;
		const float high = 32 + 5 * sinf(time * 0.6f);
		smartFor2D(i, j, across, down, land, lake, table, depth)
		{
			lake(i, j) = high;
			table(i, j) = land(i, j) > high ? high + (land(i, j) - high) * 0.4f : high;
			depth(i, j) = land(i, j) > high ? land(i, j) - table(i, j) : 0;
		};
		const int middle = h / 2;
		smartFor(i, across, land, table, ground, level) { ground[i] = land(i, middle); level[i] = table(i, middle); };
	}
};

// ---- 4. flows: lines, arrows, and a surface in the middle

struct Flow
{
	static const int w = 240, h = 160;
#ifdef SMART_CUDA
	static const int n = 64;
#else
	static const int n = 32;
#endif
	smartMemory<float> u = smartOwn<float>(w, h), v = smartOwn<float>(w, h), speed = smartOwn<float>(w, h);
	smartMemory<float> x = smartOwn<float>(n, n, n), y = smartOwn<float>(n, n, n), z = smartOwn<float>(n, n, n), blob = smartOwn<float>(n, n, n);
	smartPage &page;
	float time = 0;

	explicit Flow(smartPage &all) : page(all.view("flow", 2, 2))
	{
		next(0);
		page[0].title("Speed, and where it flows").image(speed, "speed").streamlines(u, v, "flow").axes("x", "y");
		page[1].title("In 3D, around a surface").surface(blob, 0.6f).streamlines(x, y, z);
		page[2].title("The same as arrows").arrows(u, v);
		page[3].title("The surface, with colors for one direction").surface(blob, 0.45f, x);
	}
	void next(float seconds)
	{
		time += seconds;
		const float t = time;
		const int across = w, down = h, size = n;
		smartFor2D(i, j, across, down, u, v, speed) // whirls that move
		{
			const float a = i * 0.04f - 0.2f * t, b = j * 0.04f;
			u(i, j) = 0.5f + sinf(a) * cosf(b); v(i, j) = -cosf(a) * sinf(b);
			speed(i, j) = sqrtf(u(i, j) * u(i, j) + v(i, j) * v(i, j));
		};
		smartFor3D(i, j, k, size, size, size, x, y, z, blob) // two balls that melt together, in a flow that turns
		{
			const float a = (i + 0.5f) / size * 2 - 1, b = (j + 0.5f) / size * 2 - 1, c = (k + 0.5f) / size * 2 - 1, far = 0.35f + 0.15f * sinf(t);
			x(i, j, k) = -c - 0.2f * a; y(i, j, k) = 0.35f * cosf(3 * a); z(i, j, k) = a - 0.2f * c;
			blob(i, j, k) = expf(-9 * ((a - far) * (a - far) + b * b + c * c)) + expf(-9 * ((a + far) * (a + far) + b * b + c * c));
		};
	}
};

// ---- 5. your own drawing next to charts: points that move, and what they have in common

struct Motion
{
	static const int n = 20000;
	smartMemory<float4> points = smartOwn<float4>(n);
	smartMemory<float> speed = smartOwn<float>(n);
	smartMemory<uchar4> waves = smartOwn<uchar4>(400, 300);
	smartPage &page;
	float time = 0;

	explicit Motion(smartPage &all) : page(all.view("points", 3, 1))
	{
		next(0);
		page[0].title("Points").points(points, speed, 0.012f);
		page[1].title("Their speed").histogram(speed, 60).axes("speed", "how many");
		page[2].title("Your own picture").picture(waves);
	}
	void next(float seconds)
	{
		time += seconds;
		const float t = time;
		const int count = n;
		smartFor(i, count, points, speed)
		{
			const float2 a = randomPair(i), b = randomPair(i + 1000000);
			const float far = 0.15f + 0.3f * fabsf(a.x), turn = 6.28f * a.y + t / sqrtf(far) * 0.6f;
			points[i] = make_float4(far * cosf(turn), 0.05f * b.x, far * sinf(turn), 1);
			speed[i] = 1 / sqrtf(far);
		};
		smartFor2D(i, j, 400, 300, waves)
		{
			const float a = sqrtf((float)((i - 120) * (i - 120) + (j - 150) * (j - 150))), b = sqrtf((float)((i - 280) * (i - 280) + (j - 150) * (j - 150)));
			const float v = 0.5f + 0.25f * (sinf(a * 0.25f - 3 * t) + sinf(b * 0.25f - 3 * t));
			waves(i, j) = make_uchar4((unsigned char)(40 * v), (unsigned char)(120 * v), (unsigned char)(60 + 180 * v), 255);
		};
	}
};

// ---- all together: a first view with one panel of each. a click on its title opens the rest

struct Gallery
{
	smartPage page = smartPage(2, 2);
	Charts charts = Charts(page);
	Scan scan = Scan(page);
	Land land = Land(page);
	Flow flow = Flow(page);
	Motion motion = Motion(page);

	Gallery()
	{
		page.name("overview");
		page[0].title("Flow in a river").opens("charts").line(charts.day, charts.model, "model").scatter(charts.day, charts.flow, "measured");
		page[1].title("Land and water").opens("land").terrain(land.land).water(land.lake);
		page[2].title("Whirls").opens("flow").image(flow.speed, "speed").streamlines(flow.u, flow.v, "flow");
		page[3].title("A scan").opens("scan").volume(scan.head, smartSurface, 0.3f).cut();
	}
	void next(float seconds) // only what is seen
	{
		const std::string seen = page.opens();
		if (seen == "land" || seen == "overview") land.next(seconds);
		if (seen == "flow" || seen == "overview") flow.next(seconds);
		if (seen == "points") motion.next(seconds);
	}
};

int main(int argc, char **argv)
try
{
	Gallery gallery;
	if (argc > 1)
	{
		for (const char *view : {"overview", "charts", "scan", "land", "flow", "points"})
		{
			gallery.page.open(view);
			gallery.next(1);
			smartSave(gallery.page, (std::string(argv[1]) + "/gallery_" + view + ".png").c_str(), 1400, 900);
		}
		return 0;
	}
	// the usual keys. for your own: gallery.page.key(smartFlyForward, GLFW_KEY_UP);
	smartWindow window(1400, 900, "Smart CUDA gallery");
	smartTimer timer;
	while (window.isOpen())
	{
		const float seconds = (float)timer.milliseconds() / 1000;
		timer.restart();
		gallery.next(seconds < 0.1f ? seconds : 0.1f);
		window.show(gallery.page);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
