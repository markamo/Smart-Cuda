// Tests for smartWindow, with hidden windows. Exit code 77 means there is no display to test on.
#include "smartCuda_lib/smartCuda_window.h"

static int failures = 0;
#define CHECK(x) do { if (!(x)) { failures++; printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)
#define CHECK_ERROR(x) do { bool _thrown = false; try { x; } catch (const smartError &) { _thrown = true; } \
	if (!_thrown) { failures++; printf("FAILED %s:%d: no error from %s\n", __FILE__, __LINE__, #x); } } while (0)

static bool same(uchar4 a, uchar4 b) { return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w; }

// shows 0, 1, 2... and compares every pixel with the color it must have
template <typename T, int location> static void checkShow(smartWindow &window, int w, int h)
{
	std::vector<T> v(w * h);
	for (int i = 0; i < w * h; i++) v[i] = (T)i;
	auto data = smartOwn<T, location>(w, h);
	data = v;
	for (int automatic = 0; automatic < 2; automatic++)
	{
		if (automatic) window.show(data); else window.show(data, 0, (float)(w * h - 1));
		std::vector<uchar4> image = window.image();
		int wrong = 0;
		for (int i = 0; i < w * h; i++)
		{
			uchar4 want = smartDetail::heatColor((float)i / (w * h - 1)), got = image[i];
			wrong += abs(want.x - got.x) > 1 || abs(want.y - got.y) > 1 || abs(want.z - got.z) > 1;
		}
		CHECK((int)image.size() == w * h && wrong == 0);
	}
	CHECK(data.toVector() == v); // showing does not change the data
}

int main()
{
	try { smartWindow probe(64, 64, "test", false); }
	catch (const smartError &e) { printf("skipped, %s\n", e.what()); return 77; }

	try
	{
		smartWindow window(320, 200, "test", false);
		CHECK(window.isOpen());
		CHECK_ERROR(window.savePicture("/nothing/shown/yet.ppm"));
		int before = smartCurrentDevice();
		for (int device = 0; device < smartDeviceCount(); device++)
		{
			smartOnDevice on(device);
			checkShow<float, smartDevice>(window, 64, 48);
			checkShow<int, smartDevice>(window, 33, 7);
		}
		CHECK(smartCurrentDevice() == before);
		checkShow<double, smartHost>(window, 100, 100);
		checkShow<float, smartPinnedHost>(window, 100, 1);
		checkShow<float, smartUnified>(window, 100, 20);

		auto a = smartOwn<float>(4);
		a = {NAN, 0, INFINITY, 2};
		window.show(a);
		std::vector<uchar4> image = window.image();
		CHECK(same(image[0], make_uchar4(128, 128, 128, 255)) && same(image[1], smartDetail::heatColor(0)));
		CHECK(same(image[2], smartDetail::heatColor(1)) && same(image[3], smartDetail::heatColor(1)));
		a = {5, 5, 5, 5};
		window.show(a); // no range at all
		CHECK(same(window.image()[0], smartDetail::heatColor(0)));

		// before and after, with the divider in the middle, and an overlay
		auto first = smartOwn<float>(8, 2), after = smartOwn<float>(8, 2);
		after = std::vector<float>(16, 1.0f);
		window.compare(first, after, 0, 1);
		image = window.image();
		CHECK(same(image[0], make_uchar4(0, 0, 0, 255)) && same(image[11], make_uchar4(0, 0, 0, 255)));
		CHECK(same(image[4], make_uchar4(255, 160, 0, 255)) && same(image[5], make_uchar4(255, 255, 255, 255)));
		std::vector<float> v(16, 1.0f), w(16, 0.0f);
		v[1] = 0; w[0] = 3;
		first = v;
		after = w;
		window.overlay(first, after);
		image = window.image();
		CHECK(same(image[0], smartDetail::heatColor(1)) && same(image[1], make_uchar4(0, 0, 0, 255)) && same(image[2], make_uchar4(255, 255, 255, 255)));
		CHECK_ERROR(window.compare(first, a));

		smartPipeline<float> p;
		p.add("copy", [](const smartMemory<float> &in, smartMemory<float> &out) { out = in; });
		for (int device = 0; device < smartDeviceCount(); device++) // also from the other GPU
		{
			smartOnDevice on(device);
			smartMemory<float> input;
			input = first;
			p.run(input);
			window.show(p, 0, 1);
			image = window.image();
			CHECK(same(image[0], make_uchar4(255, 255, 255, 255)) && same(image[1], make_uchar4(0, 0, 0, 255)));
		}
		smartPipeline<float> shapes; // layers that cannot be compared with the input are shown alone
		shapes.add("planes", {2, 2, 3}, [](const smartMemory<float> &, smartMemory<float> &out) { out = {0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1}; });
		shapes.run(first);
		smartWindow other(64, 64, "test", false);
		other.show(shapes, 0, 1);
		image = other.image();
		CHECK(image.size() == 16 && same(image[0], make_uchar4(0, 0, 0, 255)) && same(image[2], make_uchar4(255, 255, 255, 255)) && same(image[13], make_uchar4(255, 255, 255, 255)));
		smartPipeline<float> graph; // branches, other types and pictures
		auto numbers = graph.add("whole", [](const smartMemory<float> &in, smartMemory<int> &out) { out = std::vector<int>((size_t)in.size(), 3); });
		graph.add("picture", [](const smartMemory<int> &in, const smartMemory<float> &, smartMemory<uchar4> &out) { out = std::vector<uchar4>((size_t)in.size(), make_uchar4(1, 2, 3, 255)); }, numbers, graph.input());
		graph.run(first);
		smartWindow another(64, 64, "test", false);
		another.show(graph);
		CHECK(same(another.image()[0], make_uchar4(1, 2, 3, 255)));
		another.showAll(graph);
		CHECK(another.image().size() == 64 * 64);
		graph.add("pairs", [](const smartMemory<uchar4> &, smartMemory<float2> &out) { (void)out; });
		graph.run(first);
		smartWindow third(64, 64, "test", false);
		third.show(graph); // cannot be shown: a message
		window.label("");

		auto cube = smartOwn<float>(4, 4, 4);
		CHECK_ERROR(window.show(cube));
		window.show(cube.slice(1, 1));
		CHECK_ERROR(window.show(smartMemory<float>()));
		CHECK_ERROR(window.show(smartOwn<char>(100000)));
		window.show(a);

		// contours have about one pixel for each pixel of the window
		auto slope = smartOwn<float>(40, 25);
		std::vector<float> s(1000);
		for (int i = 0; i < 1000; i++) s[i] = (float)(i % 40);
		slope = s;
		window.showContours(slope, 4);
		CHECK(window.image().size() == 320 * 200);
		CHECK_ERROR(window.showContours(slope, 0));
		CHECK_ERROR(window.showContours(cube));

		// 3D, from every location and GPU, with axes and labels
		{ // a page of charts fills the window
			smartPage page(2, 1);
			page[0].line(std::vector<float>{1, 3, 2});
			page[1].volume(cube);
			page.key(smartFlyForward, GLFW_KEY_UP);
			window.show(page);
			window.show(page);
			image = window.image();
			CHECK(image.size() >= 320 * 200);
			double x, y;
			page[0].pixelOf(1, 3, x, y);
			const size_t wide = image.size() / 200 == 320 ? 320 : 0; // not on screens with small pixels
			if (wide > 0) CHECK(same(image[(size_t)x + wide * (size_t)(y + 1)], smartDetail::seriesColor(0)));
		}
		window.axes3D("x", "y", "z");
		window.label(2, 2, 2, "middle");
		std::vector<float> c(64, 0.0f);
		c[21] = c[42] = 1;
		std::vector<uchar4> first3D;
		for (int device = 0; device < smartDeviceCount(); device++)
		{
			smartOnDevice on(device);
			auto volume = smartOwn<float>(4, 4, 4);
			volume = c;
			window.showVolume(volume, smartVoxels, 0.5f, 0, 1);
			image = window.image();
			CHECK(image.size() == 320 * 200);
			if (device == 0) first3D = image;
			CHECK(memcmp(image.data(), first3D.data(), image.size() * sizeof(uchar4)) == 0);
			window.showVolume(smartBorrow<smartHost>(c.data(), 4, 4, 4), smartVoxels, 0.5f, 0, 1);
			image = window.image();
			CHECK(memcmp(image.data(), first3D.data(), image.size() * sizeof(uchar4)) == 0);

			auto points = smartOwn<float4>(3);
			auto values = smartOwn<float>(3);
			window.showPoints(points, 0.1f);
			std::vector<uchar4> plain = window.image();
			CHECK(plain[160 + 320 * 100].z > 100 && plain[0].z < 30);
			window.showPoints(points, 0.1f); // the light of the picture before is gone
			image = window.image();
			CHECK(memcmp(image.data(), plain.data(), image.size() * sizeof(uchar4)) == 0);
			window.showPoints(points, values, 0.1f);
			CHECK_ERROR(window.showPoints(points, slope));
			window.showBalls(points, values, 0.1f);
			window.showBalls(points, 0.1f);
			CHECK(window.image()[160 + 320 * 100].z > 100);

			auto picture = smartOwn<uchar4>(5, 3); // your own colors
			std::vector<uchar4> mine(15);
			for (int i = 0; i < 15; i++) mine[i] = make_uchar4((unsigned char)i, (unsigned char)(255 - i), 7, 255);
			picture = mine;
			window.show(picture);
			image = window.image();
			CHECK(image.size() == 15 && memcmp(image.data(), mine.data(), 60) == 0);
			window.show(smartBorrow(mine));
			CHECK(window.image().size() == 15 && window.scroll() == 0);
		}
		smartSize mi, mj;
		CHECK(!window.mouse(mi, mj)); // the mouse turns the scene instead
		CHECK(!window.mouse(mi, mj, -1) && !window.held('W') && !window.held(-5) && !window.held(100000));
		CHECK_ERROR(window.showVolume(smartMemory<float>()));
		window.saveWindow("smartWindow_test.ppm");
		FILE *f = fopen("smartWindow_test.ppm", "rb");
		int pw = 0, ph = 0;
		CHECK(f && fscanf(f, "P6 %d %d", &pw, &ph) == 2 && pw == 320 && ph == 200);
		if (f) fclose(f);
		remove("smartWindow_test.ppm");
		window.clearLabels();
		window.axes("x", "y", 0, 1, 5, 5);
		window.show(slope);
		window.saveWindow("smartWindow_test.ppm");
		remove("smartWindow_test.ppm");
		window.noAxes();

		smartWindow second(64, 64, "second", false);
		second.show(cube.slice(0, 1));
		window.show(a);
		CHECK(window.image().size() == 4 && second.image().size() == 16);
		smartWait(); // no errors left behind
		if (window.device() >= 0) printf("drawn directly by GPU %d\n", window.device());
		else printf("drawn through the CPU\n");
	}
	catch (const std::exception &e) { failures++; printf("FAILED, unexpected error: %s\n", e.what()); }
	printf(failures ? "%d check(s) FAILED\n" : "All window tests passed\n", failures);
	return failures ? 1 : 0;
}
