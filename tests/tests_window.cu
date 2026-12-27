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
		CHECK_ERROR(window.save("/nothing/shown/yet.ppm"));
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
		window.label("");

		auto cube = smartOwn<float>(4, 4, 4);
		CHECK_ERROR(window.show(cube));
		window.show(cube.slice(1, 1));
		CHECK_ERROR(window.show(smartMemory<float>()));
		CHECK_ERROR(window.show(smartOwn<char>(100000)));
		window.show(a);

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
