// Tests for smartPage: what is drawn where, moving and zooming, keys, and errors. Without a window, on the GPU and on the CPU
#include "smartCuda_lib/smartCuda_page.h"
#include <array>
#include <map>

static int failures = 0;
#define CHECK(...) do { if (!(__VA_ARGS__)) { failures++; printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); } } while (0)
template <typename F> void checkError(const F &f, const char *word, int line)
{
	try { f(); }
	catch (const smartError &e)
	{
		if (strstr(e.what(), word) == NULL) { failures++; printf("FAILED line %d: another error: %s\n", line, e.what()); }
		return;
	}
	failures++;
	printf("FAILED line %d: no error\n", line);
}
static bool near(double a, double b, double most = 1e-6) { return fabs(a - b) <= most * (1 + fabs(b)); }
static bool same(uchar4 a, uchar4 b) { return abs(a.x - b.x) < 4 && abs(a.y - b.y) < 4 && abs(a.z - b.z) < 4; }
static const uchar4 empty = smartDetail::background();

struct Picture
{
	smartSize w;
	std::vector<uchar4> pixels;
	Picture(smartPage &page, smartSize _w, smartSize h) : w(_w), pixels(page.draw(w, h).toVector()) {}
	uchar4 at(double x, double y) const { return pixels[(size_t)x + w * (size_t)y]; }
	uchar4 in(const smartPanel &p, double x, double y, double dx = 0, double dy = 0) const { double i, j; p.pixelOf(x, y, i, j); return at(i + dx, j + dy); }
	bool operator==(const Picture &o) const { return w == o.w && memcmp(pixels.data(), o.pixels.data(), pixels.size() * sizeof(uchar4)) == 0; }
	size_t count(uchar4 c) const { size_t n = 0; for (uchar4 p : pixels) n += same(p, c); return n; }
};
static uchar4 color(int slot) { return smartDetail::seriesColor(slot); }

// the mouse and the keys
struct Hand
{
	smartPage &page;
	smartDetail::PageInput in;
	explicit Hand(smartPage &p) : page(p) {}
	Hand &at(double x, double y) { in.x = x; in.y = y; page.react(in); return *this; }
	Hand &button(bool left, bool right) { in.left = left; in.right = right; page.react(in); return *this; }
	Hand &drag(double x0, double y0, double x1, double y1, bool right = false) { at(x0, y0).button(!right, right).at(x1, y1).button(false, false); return *this; }
	Hand &scroll(double s) { in.scroll = s; page.react(in); in.scroll = 0; return *this; }
	Hand &press(smartAction a, double seconds = 0) { in.does[a] = true; in.seconds = seconds; page.react(in); in.does[a] = false; return *this; }
};

void testCharts()
{
	smartPage page(2, 2);
	auto x = smartOwn<float>(3), y = smartOwn<float>(3);
	x = {1, 2, 3}; y = {10, 30, 20};
	page[0].scatter(x, y).axes("x", "y").title("points");
	page[1].line(std::vector<double>{0, 1, 2, 3, 4}, std::vector<double>{5, 5, NAN, 7, 7}, "line");
	page[2].bars(std::vector<int>{4, 8, -2}, {"a", "b", "c"});
	page[3].histogram(std::vector<float>{0, 0, 0, 1, 1, 2, 3, 4}, 4);
	Picture p(page, 1000, 800);
	for (int i = 0; i < 3; i++) CHECK(same(p.in(page[0], i + 1, y.get(i)), color(0)));
	CHECK(!same(p.in(page[0], 1.5, 20), color(0)));
	CHECK(same(p.in(page[1], 0.5, 5), color(0)) && same(p.in(page[1], 3.5, 7), color(0)));
	CHECK(!same(p.in(page[1], 1.5, 5), color(0)) && !same(p.in(page[1], 2.5, 7), color(0)) && !same(p.in(page[1], 2, 6), color(0))); // a gap
	CHECK(same(p.in(page[2], 0, 2), color(0)) && same(p.in(page[2], 1, 7), color(0)) && same(p.in(page[2], 2, -1), color(0)));
	CHECK(!same(p.in(page[2], 0, 5), color(0)) && !same(p.in(page[2], 0, -1), color(0)) && !same(p.in(page[2], 0.5, 1), color(0)));
	CHECK(page[2].lowY() < -2 && page[2].highY() > 8);
	// 3, 2, 1 and 2 values: the last step includes the largest one
	const uchar4 bar = p.in(page[3], 0.5, 1.3); // not on a line of the grid, which shines through
	CHECK(!same(bar, empty));
	CHECK(same(p.in(page[3], 0.5, 2.8), bar) && same(p.in(page[3], 1.5, 1.8), bar) && !same(p.in(page[3], 1.5, 2.2), bar) && !same(p.in(page[3], 2.5, 1.2), bar) && same(p.in(page[3], 3.5, 1.8), bar) && !same(p.in(page[3], 3.5, 2.2), bar));

	// the page looks at the arrays: new data is drawn, and the ranges follow
	y = {10, 90, 20};
	Picture q(page, 1000, 800);
	CHECK(page[0].highY() > 90 && same(q.in(page[0], 2, 90), color(0)));
	CHECK(Picture(page, 1000, 800) == q); // and the same data gives the same picture
}

void testManyAndLogs()
{
	const smartSize n = 200000;
	auto x = smartOwn<double>(n);
	auto y = smartOwn<int>(n);
	smartFor(i, n, x, y) { x[i] = i % 1000; y[i] = (int)(i % 1000 / 10); };
	smartPage page;
	page[0].scatter(x, y);
	Picture p(page, 700, 500);
	CHECK(!same(p.in(page[0], 505, 50), empty) && same(p.in(page[0], 250, 75, 1), empty));

	smartPage logs;
	logs[0].line(std::vector<float>{1, 10, 100, 1000}, std::vector<float>{1000, 100, 10, 1}).logX().logY().rangeX(1, 1000).rangeY(1, 1000);
	Picture q(logs, 700, 500);
	CHECK(same(q.in(logs[0], sqrt(1000.0), sqrt(1000.0)), color(0)));
	CHECK(near(logs[0].lowX(), 1) && near(logs[0].highY(), 1000));
	logs[0].line(std::vector<float>{0, 10, -1, 1000}, std::vector<float>{0, 100, 5, 1}, "other"); // 0 has no logarithm
	Picture(logs, 700, 500);

	smartPage band;
	band[0].band(std::vector<float>{0, 1, 2}, std::vector<float>{1, 1, 1}, std::vector<float>{2, 3, 2}, "band").line(std::vector<float>{0, 1, 2}, std::vector<float>{1.5f, 2, 1.5f}, "line").level(2.5, "limit");
	Picture r(band, 700, 500);
	CHECK(!same(r.in(band[0], 1, 2.8), empty) && same(r.in(band[0], 0.1, 2.8), empty) && same(r.in(band[0], 1, 2), color(1)));
}

void testLayers()
{
	smartPage page;
	auto a = smartOwn<float>(100), b = smartOwn<float>(100);
	smartFor(i, 100, a, b) { a[i] = 1; b[i] = 3; };
	for (int frame = 0; frame < 3; frame++) // giving the data again in each frame does not add layers
	{
		page[0].line(a, "one").line(b, "two");
		Picture p(page, 600, 400);
		CHECK(same(p.in(page[0], 50.5, 1), color(0)) && same(p.in(page[0], 50.5, 3), color(1)));
	}
	page[0].line(std::vector<float>(100, 2), "one"); // the same layer with other data
	CHECK(same(Picture(page, 600, 400).in(page[0], 50.5, 2), color(0)));
	page[0].show("one", false);
	CHECK(!page[0].isShown("one") && page[0].isShown("two"));
	Picture p(page, 600, 400);
	CHECK(same(p.in(page[0], 50.5, 3), color(1))); // its color stays
	Hand(page).at(300, 200).press(smartLayer1);
	CHECK(page[0].isShown("one"));
	Hand(page).at(14, 13).button(true, false).button(false, false); // a click on the first name
	CHECK(!page[0].isShown("one"));
	page[0].clear().line(a.slice(0, 50), "part").line(smartOwn<float>(10), "temporary"); // one is borrowed, the other taken over
	Picture q(page, 600, 400);
	CHECK(same(q.in(page[0], 20.5, 1), color(0)) && same(q.in(page[0], 5.5, 0), color(1)));
	checkError([&] { page[0].show("three"); }, "three", __LINE__);
}

void testMoving()
{
	smartPage page(2, 1);
	page[0].line(std::vector<float>{0, 1, 0, 1}).rangeX(0, 3).rangeY(0, 1);
	page[1].line(std::vector<float>{0, 1, 0, 1}).rangeX(0, 3).rangeY(0, 1);
	page.draw(1000, 500);
	Hand hand(page);
	double x, y, u, v;
	page[0].pixelOf(1, 0.5, x, y);
	hand.at(x, y).scroll(3);
	page.draw(1000, 500);
	page[0].pixelOf(1, 0.5, u, v);
	CHECK(fabs(u - x) < 0.01 && fabs(v - y) < 0.01);                 // it zooms at the mouse
	CHECK(near(page[0].highX() - page[0].lowX(), 3 * pow(0.85, 3)) && near(page[1].highX(), 3));
	hand.drag(x, y, x + 40, y - 20);
	page.draw(1000, 500);
	page[0].pixelOf(1, 0.5, u, v);
	CHECK(fabs(u - x - 40) < 0.01 && fabs(v - y + 20) < 0.01);       // the place moves with the mouse
	hand.drag(x, y, 900, y);                                         // it started in panel 0, so panel 1 does not move
	page.draw(1000, 500);
	CHECK(near(page[1].lowX(), 0) && near(page[1].highX(), 3));
	hand.at(x, y).press(smartReset);
	page.draw(1000, 500);
	CHECK(near(page[0].lowX(), 0) && near(page[0].highX(), 3));
	hand.at(x, y).press(smartOnePanel);
	page.draw(1000, 500);
	page[0].pixelOf(3, 0, u, v);
	CHECK(u > 900);
	hand.press(smartOnePanel);
	page.draw(1000, 500);
	page[0].pixelOf(3, 0, u, v);
	CHECK(u < 500);
	for (int k = 0; k < 400; k++) hand.at(x, y).scroll(2);           // it stops before the numbers have no more digits
	page.draw(1000, 500);
	CHECK(page[0].highX() > page[0].lowX());
	for (int k = 0; k < 800; k++) hand.at(x, y).scroll(-2);
	page.draw(1000, 500);
	CHECK(page[0].highX() > page[0].lowX() && page[0].highX() < 1e31);
}

void testKeys()
{
	smartPage page;
	CHECK(page.key(smartFlyForward) == 'W' && page.key(smartReset) == 'R' && page.key(smartLayer9) == '9' && page.key(smartHelp) == 'H');
	page.key(smartFlyForward, 'i');                                  // small letters are fine
	CHECK(page.key(smartFlyForward) == 'I' && page.key(smartFlyBack) == 'S'); // the others keep theirs
	page.key(smartNextStyle, 'R');                                   // this key had another action
	CHECK(page.key(smartNextStyle) == 'R' && page.key(smartReset) == 0);
	page.key(smartReset, 0);
	page.key(smartCut, 0);                                           // more than one without a key
	CHECK(page.key(smartReset) == 0 && page.key(smartCut) == 0 && page.key(smartHelp) == 'H');
	page[0].line(std::vector<float>{0, 1});
	Picture before(page, 800, 600);
	Hand(page).press(smartHelp);
	Picture help(page, 800, 600);
	CHECK(!(help == before));
	page.key(smartFlyForward, 'U');
	CHECK(!(Picture(page, 800, 600) == help));                       // the help shows the keys that are used
	Hand(page).press(smartHelp);
	CHECK(Picture(page, 800, 600) == before);
	page.noKeys();
	for (int a = 0; a < smartActions; a++) CHECK(page.key((smartAction)a) == 0);
	checkError([&] { page.key(smartActions, 'A'); }, "action", __LINE__);
}

void testMapsAndVolumes()
{
	auto map = smartOwn<float>(40, 20);
	smartFor2D(i, j, 40, 20, map) { map(i, j) = (float)(i >= 20) + 2 * (j >= 10); };
	smartPage flat;
	flat[0].image(map, "", smartGray, 0, 3);
	Picture m(flat, 800, 500);
	CHECK(m.in(flat[0], 5, 5).x < 5 && near(m.in(flat[0], 30, 5).x, 85, 0.05) && near(m.in(flat[0], 5, 15).x, 170, 0.05) && m.in(flat[0], 30, 15).x > 250);
	double x0, y0, x1, y1;
	flat[0].pixelOf(0, 0, x0, y0); flat[0].pixelOf(10, 10, x1, y1);
	CHECK(near(x1 - x0, y1 - y0) && y1 > y0); // square elements, row 0 at the top
	auto effect = smartOwn<float>(40, 20);
	effect = map;
	flat[0].image(effect, "effect", smartHeat, 0, 3);
	CHECK(same(Picture(flat, 800, 500).in(flat[0], 5, 5), m.in(flat[0], 5, 5))); // 0 covers nothing
	flat[0].clear().contours(map, 4);
	Picture(flat, 800, 500);

	const int n = 32;
	auto cube = smartOwn<float>(n, n, n);
	smartFor3D(i, j, k, n, n, n, cube) { cube(i, j, k) = i > 4 && j > 4 && k > 4 && i < 27 && j < 27 && k < 27 ? 0.5f + 0.01f * i : 0; };
	smartPage page(2, 2);
	page.explore(cube, 0.3f, 0, 1);
	Picture p(page, 900, 700);
	CHECK(page.chosenX() == 16 && page.chosenY() == 16 && page.chosenZ() == 16);
	CHECK(near(p.in(page[2], 10, 20, 2, 2).x, 0.6 * 255, 0.05) && p.in(page[2], 2, 20, 2, 2).x < 5);
	double x, y;
	page[2].pixelOf(8, 22, x, y);
	Hand hand(page);
	hand.at(x, y).button(true, false).button(false, false); // a click on one slice moves the others
	CHECK(page.chosenX() == 8 && page.chosenY() == 22 && page.chosenZ() == 16);
	Picture q(page, 900, 700);
	CHECK(near(q.in(page[3], 15, 10, 2, 2).x, 0.58 * 255, 0.05));   // along x, now through 8
	hand.at(x, y).press(smartNextSlice).press(smartNextSlice).press(smartLastSlice);
	CHECK(page.chosenZ() == 17);
	for (int k = 0; k < 40; k++) hand.press(smartNextSlice);
	CHECK(page.chosenZ() == n - 1);
	page.choose(1, 2, 3000);
	CHECK(page.chosenX() == 1 && page.chosenY() == 2 && page.chosenZ() == n - 1);

	// turn, zoom, fly and look along an axis
	const smartCamera c = page[1].camera;
	page.choose(16, 16, 16);
	page.draw(900, 700);
	hand.drag(680, 200, 720, 200);
	CHECK(page[1].camera.yaw != c.yaw && near(page[1].camera.pitch, c.pitch));
	hand.drag(680, 200, 720, 230, true);
	CHECK(page[1].camera.x != c.x && page[1].camera.y > c.y);
	hand.at(680, 200).scroll(1);
	CHECK(near(page[1].camera.zoom, c.zoom * 1.1));
	hand.press(smartReset);
	CHECK(near(page[1].camera.yaw, c.yaw) && page[1].camera.x == c.x && near(page[1].camera.zoom, c.zoom));
	hand.press(smartLookZ).press(smartFlyForward, 0.1);
	CHECK(page[1].camera.yaw == 0 && near(page[1].camera.x, c.x) && fabs(page[1].camera.z - c.z) > 0.01);
	const smartDetail::Eye eye = smartDetail::eyeOf(page[1].camera, 100, 100);
	hand.in.does[smartLookAround] = true;
	hand.drag(680, 200, 720, 190);
	hand.in.does[smartLookAround] = false;
	const smartDetail::Eye now = smartDetail::eyeOf(page[1].camera, 100, 100);
	CHECK(near(now.position.x, eye.position.x, 1e-4) && near(now.position.z, eye.position.z, 1e-4) && now.forward.x != eye.forward.x);
	page[1].reset();
	Picture cut(page, 900, 700);
	hand.at(680, 200).press(smartCut);
	CHECK(!(Picture(page, 900, 700) == cut));
	for (int k = 0; k < 3; k++) { hand.press(smartNextStyle); page.draw(900, 700); }
}

void testLandAndPictures()
{
	const int w = 60, h = 40;
	auto land = smartOwn<float>(w, h), lake = smartOwn<float>(w, h), wet = smartOwn<float>(w, h), rock = smartOwn<float>(w, h);
	smartFor2D(i, j, w, h, land, lake, wet, rock) { land(i, j) = 10 + 5 * sinf(i * 0.2f) * cosf(j * 0.2f); lake(i, j) = 9; wet(i, j) = 6; rock(i, j) = 2; };
	smartPage page(3, 1);
	page[0].terrain(land);
	page[1].terrain(land).water(lake).groundwater(wet).below(rock);
	page[2].terrain(land).paint(rock).cells(1, 1).tall(2).cut();
	Picture p(page, 1200, 400);
	size_t seen[3] = {0, 0, 0}, blue[3] = {0, 0, 0};
	for (int j = 40; j < 330; j++)
		for (int i = 0; i < 1200; i++)
		{
			const uchar4 c = p.at(i, j);
			if (!same(c, empty)) { seen[i / 400]++; blue[i / 400] += c.z > c.x + 40; }
		}
	CHECK(seen[0] > 10000 && seen[1] > 10000 && seen[2] > 10000 && blue[0] == 0 && blue[1] > 3000);
	checkError([&] { page[0].water(smartOwn<float>(3, 3)); }, "60 x 40", __LINE__);
	smartPage other(2, 1);
	checkError([&] { other[0].water(lake); }, "terrain", __LINE__);
	checkError([&] { other[0].terrain(smartOwn<float>(5)); }, "2 x 2", __LINE__);

	auto mine = smartOwn<uchar4>(50, 50);
	smartFor2D(i, j, 50, 50, mine) { mine(i, j) = i < 25 ? make_uchar4(200, 10, 10, 255) : make_uchar4(10, 200, 10, 255); };
	other[0].picture(mine);
	auto points = smartOwn<float3>(1);
	points = {make_float3(0, 0, 0)};
	other[1].balls(points, 0.2f);
	Picture q(other, 800, 400);
	CHECK(same(q.in(other[0], 10, 25), make_uchar4(200, 10, 10, 255)) && same(q.in(other[0], 40, 25), make_uchar4(10, 200, 10, 255)));
	CHECK(!same(q.at(602, 200), empty) && same(q.at(420, 200), empty));
	checkError([&] { other[1].scatter(lake, lake); }, "3D", __LINE__);
}

void testOther()
{
	checkError([] { smartPage(0, 1); }, "panels", __LINE__);
	smartPage page(2, 2);
	checkError([&] { page[4]; }, "0 to 3", __LINE__);
	checkError([&] { page[0].scatter(std::vector<float>{1, 2}, std::vector<float>{1}); }, "scatter", __LINE__);
	checkError([&] { page[0].bars(std::vector<float>{1, 2}, {"a"}); }, "names", __LINE__);
	checkError([&] { page[0].histogram(std::vector<float>{1, 2}, 257); }, "256", __LINE__);
	checkError([&] { page[0].rangeX(2, 1); }, "range", __LINE__);
	checkError([&] { page[0].logY().rangeY(0, 1); }, "logarithm", __LINE__);
	checkError([&] { smartPage small(2, 1); small.explore(smartOwn<float>(4, 4, 4)); }, "2, 2", __LINE__);
	page[0].span(2).line(std::vector<float>{1, 1, 1});                  // all the same
	page[2].line(std::vector<float>());                                 // nothing at all
	page[3].scatter(std::vector<float>{NAN, NAN}, std::vector<float>{1, INFINITY}).histogram(std::vector<float>{5, 5});
	for (smartSize size : {1, 7, 40, 100, 333}) page.draw(size, size);  // no room is not an error
	Picture p(page, 800, 600);
	CHECK(same(p.in(page[0], 1.5, 1), color(0)));
	auto cpu = smartOwn<float, smartHost>(3);                           // CPU memory
	for (int i = 0; i < 3; i++) cpu(i) = 2;
	page[0].line(cpu);
	CHECK(same(Picture(page, 800, 600).in(page[0], 1.5, 2), color(0)));
}

void testFlowsAndMeshes()
{
	// a flow to the right: arrows point there, and the lines are level
	const int w = 60, h = 40, n = 24;
	auto u = smartOwn<float>(w, h), v = smartOwn<float>(w, h);
	smartFor(i, w * h, u) { u[i] = 2; };
	smartPage flat(2, 1);
	flat[0].arrows(u, v);
	flat[1].streamlines(u, v);
	Picture p(flat, 1000, 400);
	for (int k = 0; k < 2; k++)
	{
		double x0, y0, x1, y1;
		flat[k].pixelOf(2, 2, x0, y0); flat[k].pixelOf(w - 3, h - 3, x1, y1);
		size_t drawn = 0, level = 0;
		for (int j = (int)y0; j < (int)y1; j++)
			for (int i = (int)x0; i < (int)x1; i++) if (!same(p.at(i, j), empty)) { drawn++; level += !same(p.at(i + 1, j), empty) || !same(p.at(i - 1, j), empty); }
		CHECK(drawn > 1000 && level > drawn * 0.95);
	}
	checkError([&] { flat[0].arrows(u, smartOwn<float>(3)); }, "flow", __LINE__);
	checkError([&] { flat[0].arrows(smartOwn<float>(4, 4, 4), smartOwn<float>(4, 4, 4)); }, "3 directions", __LINE__);

	// a ball in 3D data: its triangles are on the ball, closed, and as large as they should be
	auto ball = smartOwn<float>(n, n, n);
	smartFor3D(i, j, k, n, n, n, ball) { const float x = i - 11.5f, y = j - 11.5f, z = k - 11.5f; ball(i, j, k) = 8 - sqrtf(x * x + y * y + z * z); };
	const std::vector<float3> t = smartTriangles(ball, 0).toVector();
	CHECK(t.size() > 3000 && t.size() % 3 == 0);
	double area = 0, wrong = 0;
	std::map<std::array<int, 6>, int> edges;
	auto near_ = [](float v) { return (int)lroundf(v * 20000); };
	for (size_t i = 0; i + 2 < t.size(); i += 3)
	{
		const float ax = t[i + 1].x - t[i].x, ay = t[i + 1].y - t[i].y, az = t[i + 1].z - t[i].z, bx = t[i + 2].x - t[i].x, by = t[i + 2].y - t[i].y, bz = t[i + 2].z - t[i].z;
		const double cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
		area += sqrt(cx * cx + cy * cy + cz * cz) / 2;
		for (int k = 0; k < 3; k++)
		{
			const float3 a = t[i + k], b = t[i + (k + 1) % 3];
			wrong = fmax(wrong, fabs(sqrt(a.x * a.x + a.y * a.y + a.z * a.z) - 8.0 / 12));
			std::array<int, 3> c = {near_(a.x), near_(a.y), near_(a.z)}, d = {near_(b.x), near_(b.y), near_(b.z)};
			if (d < c) std::swap(c, d);
			if (c != d) edges[{c[0], c[1], c[2], d[0], d[1], d[2]}]++;
		}
	}
	size_t open = 0;
	for (const auto &e : edges) open += e.second % 2;
	CHECK(wrong < 0.01 && fabs(area / (4 * 3.14159265 * 64 / 144) - 1) < 0.02 && open == 0);
	CHECK(smartTriangles(ball, 100).size() == 0);
	CHECK(smartTriangles(ball, -100).size() > 0); // all of it is inside: a closed box

	// the surface from these triangles covers the same pixels as the ball that it is, and a nearer thing covers it
	smartPage page(3, 1);
	auto triangles = smartTriangles(ball, 0);
	auto middle = smartOwn<float3>(1);
	middle = {make_float3(0, 0, 0)};
	page[0].surface(ball, 0);
	page[1].mesh(triangles);
	page[2].balls(middle, 8.0f / 12);
	for (int k = 0; k < 3; k++) page[k].camera.zoom = 1;
	Picture q(page, 1200, 400);
	int covered[3] = {0, 0, 0};
	for (int j = 0; j < 330; j++) for (int i = 60; i < 390; i++) for (int k = 0; k < 3; k++) covered[k] += !same(q.at(i + 400 * k + (k > 0) * 2, j), empty);
	CHECK(covered[0] > 10000 && abs(covered[0] - covered[1]) < covered[0] * 0.02 && abs(covered[0] - covered[2]) < covered[0] * 0.05);

	auto points = smartOwn<float3>(4);
	points = {make_float3(-1, -1, 0), make_float3(1, -1, 0), make_float3(1, 1, 0), make_float3(-1, 1, 0)};
	auto list = smartOwn<int3>(2);
	list = {make_int3(0, 1, 2), make_int3(0, 2, 3)};
	smartPage two;
	two[0].mesh(points, list, "wall").balls(middle, 0.2f, "ball"); // the wall goes through the middle of the ball
	two[0].camera.yaw = 0; two[0].camera.pitch = 0;
	Picture both(two, 400, 400);
	two[0].show("ball", false);
	Picture wall(two, 400, 400);
	CHECK(two[0].isShown("wall") && !same(wall.at(200, 200), empty) && !same(both.at(206, 206), wall.at(206, 206)) && same(both.at(120, 120), wall.at(120, 120)));
	for (int j = 130; j < 270; j++) CHECK(!same(wall.at(j, j), empty)); // no gap between the two triangles
	two[0].show("wall", false);
	CHECK(same(Picture(two, 400, 400).at(200, 200), empty));
	list = {make_int3(0, 1, 9), make_int3(-1, 2, 3)};   // points that do not exist are left out
	two[0].show("wall");
	two.draw(400, 400);
	auto a = smartOwn<float>(n, n, n);
	smartFor(i, n * n * n, a) { a[i] = 1; };
	two[0].clear().surface(ball, 0, a).streamlines(a, a, a).arrows(a, a, a);
	CHECK(two[0].isShown("surface") && two[0].isShown("flow") && two[0].isShown("arrows"));
	two[0].volume(ball);
	CHECK(!two[0].isShown("surface") && two[0].isShown("volume"));
	two.draw(400, 400);
	Hand(two).at(200, 200).press(smartLayer1).press(smartLayer2);
	CHECK(two[0].isShown("surface") && two[0].isShown("flow") && !two[0].isShown("volume"));
	two.draw(400, 400);
}

void testViews()
{
	smartPage page(2, 1);
	page.name("overview");
	page[0].title("Small").line(std::vector<float>{1, 2}).opens("details");
	checkError([&] { page.draw(800, 500); }, "details", __LINE__);
	smartPage &details = page.view("details", 1, 2);
	details[0].line(std::vector<float>{1, 2, 3});
	page.view("other")[0].bars(std::vector<float>{1, 2});
	CHECK(&page.view("details") == &details && page.opens() == "overview");
	checkError([&] { details.view("deeper"); }, "views", __LINE__);
	checkError([&] { page.open("nothing"); }, "nothing", __LINE__);

	Picture main(page, 800, 500);
	Hand hand(page);
	hand.in.seconds = 0.02;
	hand.at(30, 45);
	page.drawMoving(800, 500);
	hand.button(true, false).button(false, false);                   // a click on the title
	CHECK(page.opens() == "details");
	hand.at(400, 300);
	const std::vector<uchar4> between = page.drawMoving(800, 500).toVector();
	for (int k = 0; k < 40; k++) hand.at(400, 300);
	const std::vector<uchar4> after = page.drawMoving(800, 500).toVector();
	Picture there(page, 800, 500);
	CHECK(memcmp(between.data(), after.data(), after.size() * 4) != 0); // on the way
	CHECK(!(there == main) && there.at(790, 400).x == empty.x);
	hand.in.seconds = 0.02;
	hand.at(-1, -1).press(smartMainView, 0.02);
	CHECK(page.opens() == "overview");
	CHECK(Picture(page, 800, 500) == main);                          // pictures without a window are never in between
	hand.press(smartNextView).press(smartNextView);
	CHECK(page.opens() == "other");
	hand.press(smartNextView);
	CHECK(page.opens() == "overview");
	page.draw(800, 500);
	hand.at(130, 10).button(true, false).button(false, false);       // its name at the top
	CHECK(page.opens() == "details");
	page.key(smartNextView, 'N');
	CHECK(details.key(smartNextView) == 'N');                        // the same keys everywhere
	page.open("overview");
	page.transition(0);
	page.open("other");
	hand.at(300, 300);
	page.drawMoving(300, 200);
	CHECK(page.opens() == "other");
}

void testUpdate()
{
	const int n = 64;
	auto now = smartOwn<float>(n, n), next = smartOwn<float>(n, n);
	smartFor2D(i, j, n, n, now, next) { now(i, j) = (float)i; next(i, j) = (float)(n - 1 - i); };
	std::vector<float> x = {0, 1, 2}, y = {0, 1, 2}, z = {2, 1, 0};
	auto declare = [&](smartPage &p, const smartMemory<float> &a, const std::vector<float> &v) {
		p[0].image(a, "heat", smartHeat, 0, 64);
		p[1].line(a.slice(5, 1), "middle").line(x, v, "error").rangeX(0, 63).rangeY(0, 64);
	};
	smartPage page(2, 1), other(2, 1);
	declare(page, now, y);
	declare(other, next, z);
	const Picture first(page, 500, 300), second(other, 500, 300);
	CHECK(!(first == second));

	const float *before = now.data();
	page.update(now, next);                       // swaps, and the picture follows, also the slice
	CHECK(next.data() == before && now.get(0, 0) == 63);
	page.update("error", x, z);
	CHECK(Picture(page, 500, 300) == second);
	page.update(now, next).update("error", x, y); // and back
	CHECK(Picture(page, 500, 300) == first);
	for (int k = 0; k < 20; k++) page.update(now, next);
	CHECK(Picture(page, 500, 300) == first && now.data() == before);

	page.update("heat", next);                    // other data. the range and the colors stay
	page[1].update("middle", next.slice(5, 1)).update("error", x, z);
	CHECK(Picture(page, 500, 300) == second);
	page.update("heat", now).update("heat", next.copy()); // twice before it is drawn. a temporary is taken over
	CHECK(Picture(page, 500, 300) == second);
	CHECK(page[0].isShown("heat"));

	// in a view, with another size, and starting empty
	std::vector<float> steps, errors;
	smartPage &more = page.view("more", 2, 1);
	more[0].line(steps, errors, "growing");
	more[1].terrain(now, "land").water(next);
	page.open("more");
	page.transition(0);
	page.draw(500, 300);
	for (int k = 0; k < 10; k++) { steps.push_back((float)k); errors.push_back(k * 0.5f); }
	page.update("growing", steps, errors).update("land", next).update("water", now);
	smartPage same(1, 1);
	smartPage &sameMore = same.view("more", 2, 1);
	sameMore[0].line(steps, errors, "growing");
	sameMore[1].terrain(next, "land").water(now);
	same.name("main"); same.transition(0); same.open("more");
	CHECK(Picture(page, 500, 300) == Picture(same, 500, 300));
	more.update(now, next); // from a view, for all of the page
	page.open("main");
	CHECK(!(Picture(page, 500, 300) == second)); // the slice of next shows the other one now

	auto fails = [](auto what) { try { what(); return false; } catch (const smartError &) { return true; } };
	auto small = smartOwn<float>(3, 3);
	CHECK(fails([&] { page.update("nothing", now); }));
	CHECK(fails([&] { page.update("error", now); }));  // was a line with x and y
	CHECK(fails([&] { page.update(now, small); }));
	page[0].image(now, "twice"); page[1].line(x, "twice");
	CHECK(fails([&] { page.update("twice", now); }));

	// everything else that has data
	auto p3 = smartOwn<float3>(300);
	smartFor(i, 300, p3) { p3[i] = make_float3(sinf(i * 1.0f), cosf(i * 2.0f), sinf(i * 3.0f)); };
	auto v = smartOwn<float>(300);
	auto cube = smartOwn<float>(16, 16, 16);
	smartFor3D(i, j, k, 16, 16, 16, cube) { cube(i, j, k) = (float)(i + j + k); };
	auto colors = smartOwn<uchar4>(32, 32);
	smartPage all(5, 3);
	all[0].scatter(x, y, "a"); all[1].scatter(x, y, z, "b"); all[2].band(x, y, z, "c"); all[3].bars(y, {"p", "q", "r"}, "d"); all[4].histogram(v, 10, "e");
	all[5].contours(now, 5, "f"); all[6].slice(cube, smartAlongX, "g"); all[7].volume(cube, smartGlow, NAN, "h"); all[8].points(p3, 0.02f, "i"); all[9].balls(p3, v, 0.05f, "j");
	all[10].mesh(p3, "k").surface(cube, 20, "l").streamlines(cube, cube, cube, "m", 50); all[11].streamlines(now, next, "n").arrows(now, next, "o"); all[12].picture(colors, "p");
	all[13].surface(cube, 20, cube, "q").arrows(cube, cube, cube, "r", 5); all[14].points(p3, v, 0.02f, "s");
	const Picture whole(all, 1000, 700);
	all.update("a", x, y).update("b", x, y, z).update("c", x, y, z).update("d", y).update("e", v).update("f", now).update("g", cube).update("h", cube).update("i", p3).update("j", p3, v);
	all.update("k", p3).update("l", cube).update("m", cube, cube, cube).update("n", now, next).update("o", now, next).update("p", colors).update("q", cube, cube).update("r", cube, cube, cube).update("s", p3, v);
	CHECK(Picture(all, 1000, 700) == whole);
	auto otherCube = smartOwn<float>(16, 16, 16);
	otherCube = cube;
	auto fresh = smartOwn<float>(16, 16, 16);
	all.update(cube, fresh);
	CHECK(!(Picture(all, 1000, 700) == whole));
	all.update(cube, fresh);
	CHECK(Picture(all, 1000, 700) == whole);
}

void testAreas()
{
	const std::vector<float> x = {0, 1, 2, 3}, y = {2, 2, -2, -2}, tops = {4, 4, 4, 4}, half = {2, 2, 2, 2}, none = {0, 0, 0, 0};
	auto mixed = [](uchar4 c, float t) { return smartDetail::mixColors(empty, c, t); };
	smartPage page;
	page[0].area(x, y, "a").rangeX(0, 3).rangeY(-3, 3);
	const Picture p(page, 700, 500);
	CHECK(same(p.in(page[0], 0.3, 1.3), mixed(color(0), 0.3f)) && same(p.in(page[0], 0.3, 2.6), empty) && same(p.in(page[0], 0.3, -1.3), empty)); // from 0 up
	CHECK(same(p.in(page[0], 2.6, -1.3), mixed(color(0), 0.3f)) && same(p.in(page[0], 2.6, 1.3), empty)); // and down
	CHECK(same(p.in(page[0], 0.3, 2), color(0)));                // its line
	page[0].opacity(0.8f);
	const Picture strong(page, 700, 500);
	CHECK(same(strong.in(page[0], 0.3, 1.3), mixed(color(0), 0.8f)) && same(strong.in(page[0], 0.3, 2), color(0)));
	page.update("a", x, y);
	CHECK(Picture(page, 700, 500) == strong);                    // new data keeps the looks

	smartPage numbered;                                          // without x: the position
	numbered[0].area(y, "a").opacity(0.8f).rangeX(0, 3).rangeY(-3, 3);
	CHECK(Picture(numbered, 700, 500) == strong);

	smartPage nested;                                            // two shades of one color, and the next color after it
	nested[0].band(x, none, tops, "wide").opacity(0.2f).band(x, none, half, "narrow").sameColor().opacity(0.4f).line(x, std::vector<float>{3, 3, 3, 3}, "line").rangeY(-1, 5);
	const Picture q(nested, 700, 500);
	const uchar4 outer = mixed(color(0), 0.2f);
	CHECK(same(q.in(nested[0], 1.3, 3.6), outer) && same(q.in(nested[0], 1.3, 1.3), smartDetail::mixColors(outer, color(0), 0.4f)) && same(q.in(nested[0], 1.3, 3), color(1)));

	smartPage own;
	own[0].line(x, half, "mine").color(make_uchar4(250, 250, 10, 255)).rangeY(0, 4);
	CHECK(same(Picture(own, 700, 500).in(own[0], 1.3, 2), make_uchar4(250, 250, 10, 255)));

	smartPage logs;                                              // with logarithms, down to the bottom
	logs[0].area(std::vector<float>{1, 10, 100}, std::vector<float>{100, 100, 100}).logX().logY().rangeY(1, 1000);
	const Picture l(logs, 700, 500);
	CHECK(same(l.in(logs[0], 5, 2), mixed(color(0), 0.3f)) && same(l.in(logs[0], 5, 500), empty));

	auto fails = [](auto what) { try { what(); return false; } catch (const smartError &) { return true; } };
	auto map = smartOwn<float>(8, 8);
	smartPage wrong(2, 1);
	CHECK(fails([&] { wrong[0].opacity(0.5f); }));
	CHECK(fails([&] { wrong[0].image(map).opacity(0.5f); }));
	CHECK(fails([&] { wrong[1].line(x, y).opacity(2); }));
	CHECK(fails([&] { wrong[1].clear().line(x, y).sameColor(); }));
}

void testFilm()
{
	auto fails = [](auto what) { try { what(); return false; } catch (const smartError &) { return true; } };
	CHECK(fails([] { smartFilm film("a.mp4", 100, 100, 0); }));
	if (system("ffmpeg -version > /dev/null 2>&1") != 0) { printf("no ffmpeg: films are not tested\n"); return; }
	const int w = 161, h = 90; // an odd size becomes one wider
	char folder[] = "/tmp/smartFilmXXXXXX";
	if (mkdtemp(folder) == NULL) { CHECK(false); return; }
	const std::string path = std::string(folder) + "/it's a film.mp4";
	{
		smartFilm film(path, w, h, 25);
		auto picture = smartOwn<uchar4>(w, h);
		for (int k = 0; k < 10; k++)
		{
			const unsigned char gray = (unsigned char)(20 * k);
			smartFor2D(i, j, w, h, picture) { picture(i, j) = make_uchar4(gray, gray, gray, 255); };
			film.add(picture);
		}
		smartPage page;
		page[0].line(std::vector<float>{1, 2, 3});
		film.add(page);
		CHECK(film.size() == 11 && near(film.seconds(), 0.44));
		CHECK(fails([&] { film.add(smartOwn<uchar4>(10, 10)); }));
		film.finish();
		CHECK(fails([&] { film.add(picture); }));
	}
	// read it back
	FILE *in = popen(("ffmpeg -loglevel error -i \"" + path + "\" -f rawvideo -pix_fmt rgba -").c_str(), "r");
	std::vector<unsigned char> frame((w + 1) * h * 4);
	int count = 0;
	while (fread(frame.data(), 1, frame.size(), in) == frame.size())
	{
		if (count < 10) CHECK(abs(frame[4 * (40 * (w + 1) + 80)] - 20 * count) <= 4);
		count++;
	}
	CHECK(pclose(in) == 0 && count == 11);
	remove(path.c_str());
	CHECK(remove(folder) == 0);
	CHECK(fails([&] { smartFilm film(std::string(folder) + "/no/such.mp4", 64, 64); auto p = smartOwn<uchar4>(64, 64); for (int k = 0; k < 500; k++) film.add(p); film.finish(); }));

	// without a window the film moves the time, and a view opens in it
	smartPage page;
	page.view("more")[0].line(std::vector<float>{3, 1, 2});
	page[0].line(std::vector<float>{1, 2, 3});
	const Picture first(page, 300, 200);
	page.open("more");
	const auto between = page.drawFrame(300, 200, 0.1).toVector(), after = page.drawFrame(300, 200, 1).toVector();
	const Picture end(page, 300, 200);
	CHECK(memcmp(between.data(), after.data(), after.size() * 4) != 0 && memcmp(between.data(), first.pixels.data(), after.size() * 4) != 0);
	CHECK(memcmp(after.data(), end.pixels.data(), after.size() * 4) == 0);
}

void testCovered()
{
	const std::vector<float> y = {1, 2, 3};
	smartPage page(3, 1);
	page[0].span(2).line(y);
	page[2].line(y);
	page.draw(600, 300);
	page[1].line(y); // it would never be seen
	bool failed = false;
	try { page.draw(600, 300); } catch (const smartError &) { failed = true; }
	CHECK(failed);
}

void testPipelinePictures()
{
	auto in = smartOwn<float>(80, 60);
	smartFor2D(i, j, 80, 60, in) { in(i, j) = (float)(i + j); };
	smartPipeline<float> p;
	auto factor = p.knob("factor", 2.0f, 0, 5);
	auto a = p.add("double", smartOps::scale, p.input(), factor, 0.0f);
	p.add("sum", smartOps::sum, a, p.input());
	auto plan = smartDrawPipeline(p);            // before the first run: names and arrows
	CHECK(plan.sizeX() == 770 && plan.sizeY() == 290);
	p.run(in);
	auto done = smartDrawPipeline(p);
	CHECK(!(plan.toVector().empty()) && memcmp(plan.toVector().data(), done.toVector().data(), (size_t)plan.size() * 4) != 0);
	CHECK(smartDrawPipeline(p, 400, 900).sizeY() == 900);
	CHECK(smartDrawPipeline(p, 30, 20).sizeX() == 30);

	smartPage page;
	page[0].pipeline(p);
	const Picture boxes(page, 900, 400);
	Hand hand(page);
	hand.at(450, 200).button(true, false).button(false, false); // a click shows one alone
	const Picture alone(page, 900, 400);
	CHECK(!(alone == boxes));
	hand.button(true, false).button(false, false);
	CHECK(Picture(page, 900, 400) == boxes);
}

void testMouse()
{
	auto a = smartOwn<float>(100, 50);
	smartPage page;
	page[0].image(a).axes("x (m)", "y (m)", 0, 10, 0, 5);
	Hand hand(page);
	page.draw(900, 500);
	smartSize i = -1, j = -1;
	CHECK(!page[0].mouse(i, j));
	hand.at(400, 250);
	CHECK(page[0].mouse(i, j, -1) && !page[0].mouse(i, j));
	const smartSize i0 = i, j0 = j;
	hand.button(true, false);
	CHECK(page[0].mouse(i, j) && i == i0 && j == j0 && i > 20 && i < 80 && j > 10 && j < 40);
	hand.at(480, 250);
	CHECK(page[0].mouse(i, j) && i > i0 + 3 && j == j0);
	page.draw(900, 500);
	hand.at(400, 250);
	CHECK(page[0].mouse(i, j) && i == i0 && j == j0); // the left button draws now, and did not move the map
	hand.button(false, false);
	CHECK(!page[0].mouse(i, j));
	hand.at(5, 5).button(true, false).at(400, 250);
	CHECK(!page[0].mouse(i, j));                  // it was pressed somewhere else
}

int main()
try
{
	testCharts();
	testManyAndLogs();
	testLayers();
	testMoving();
	testKeys();
	testMapsAndVolumes();
	testLandAndPictures();
	testFlowsAndMeshes();
	testViews();
	testUpdate();
	testCovered();
	testAreas();
	testFilm();
	testPipelinePictures();
	testMouse();
	testOther();
	smartWait();
	printf(failures == 0 ? "All tests with pages passed\n" : "%d FAILED\n", failures);
	return failures != 0;
}
catch (const std::exception &e) { printf("FAILED: %s\n", e.what()); return 1; }
