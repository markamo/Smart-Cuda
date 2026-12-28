// Tests for the pictures of 3D points, volumes and contours. No window is needed.
#include "smartCuda_lib/smartCuda_030.h"

static int failures = 0;
#define CHECK(x) do { if (!(x)) { failures++; printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)
#define CHECK_ERROR(x) do { bool _thrown = false; try { x; } catch (const smartError &) { _thrown = true; } \
	if (!_thrown) { failures++; printf("FAILED %s:%d: no error from %s\n", __FILE__, __LINE__, #x); } } while (0)

typedef std::vector<uchar4> Pixels;
static bool same(uchar4 a, uchar4 b) { return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w; }
static bool same(const Pixels &a, const Pixels &b) { return a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * sizeof(uchar4)) == 0; }
static bool empty(uchar4 c) { return same(c, smartDetail::background()); }

// the middle and the size of what is not background
struct Found { double x = 0, y = 0; int count = 0, left = 1 << 30, right = -1, top = 1 << 30, bottom = -1; };
static Found find(const Pixels &p, int w)
{
	Found f;
	for (int i = 0; i < (int)p.size(); i++)
	{
		if (empty(p[i])) continue;
		int x = i % w, y = i / w;
		f.x += x + 0.5; f.y += y + 0.5; f.count++;
		if (x < f.left) f.left = x;
		if (x > f.right) f.right = x;
		if (y < f.top) f.top = y;
		if (y > f.bottom) f.bottom = y;
	}
	if (f.count) { f.x /= f.count; f.y /= f.count; }
	return f;
}
static smartCamera fromTheFront() { smartCamera c; c.yaw = c.pitch = 0; return c; }

static void testPoints()
{
	const int w = 200, h = 160;
	smartCamera front = fromTheFront();
	auto draw = [&](float x, float y, float z, const smartCamera &camera) {
		auto p = smartOwn<float3>(1);
		p = std::vector<float3>{make_float3(x, y, z)};
		return find(smartDrawPoints(p, w, h, camera, 0.05f).toVector(), w);
	};
	Found f = draw(0, 0, 0, front);
	CHECK(f.count >= 9 && f.count <= 21 && fabs(f.x - 100) < 1 && fabs(f.y - 80) < 1);
	Found right = draw(0.5f, 0, 0, front), up = draw(0, 0.5f, 0, front), near = draw(0, 0, 0.9f, front);
	CHECK(right.x > 110 && fabs(right.y - 80) < 1);  // x to the right
	CHECK(up.y < 70 && fabs(up.x - 100) < 1);        // y up
	CHECK(near.count > f.count);                     // z to the viewer
	smartCamera side = front;
	side.yaw = 1.5707963f; // from the right: z is to the left
	CHECK(draw(0, 0, 0.5f, side).x < 90 && draw(0.9f, 0, 0, side).count > f.count);
	smartCamera above = front;
	above.pitch = 1.5f;
	CHECK(draw(0, 0, 0.5f, above).y > 90);
	CHECK(draw(0, 0, 50, front).count == 0); // behind the camera
	CHECK(draw(NAN, 0, 0, front).count == 0 && draw(1e30f, 0, 0, front).count == 0);
	smartCamera moved = front;
	moved.x = 5; moved.radius = 2;
	CHECK(fabs(draw(5, 0, 0, moved).x - 100) < 1);

	// the order of the points does not matter, and neither does the location
	std::vector<float4> many(5000), reversed(5000);
	for (int i = 0; i < 5000; i++) many[i] = reversed[4999 - i] = make_float4(sinf(i * 1.3f), cosf(i * 0.7f), sinf(i * 0.31f), 1);
	auto a = smartOwn<float4>(5000);
	auto b = smartOwn<float4, smartUnified>(5000);
	a = many;
	b = reversed;
	Pixels picture = smartDrawPoints(a, w, h).toVector();
	CHECK(find(picture, w).count > 1000);
	CHECK(same(picture, smartDrawPoints(b, w, h).toVector()));
	CHECK(same(picture, smartDrawPoints(smartBorrow(many), w, h).toVector()));

	auto values = smartOwn<float>(5000), few = smartOwn<float>(3);
	CHECK(find(smartDrawPoints(a, values, w, h).toVector(), w).count > 1000);
	CHECK_ERROR((void)smartDrawPoints(a, few, w, h));
	CHECK_ERROR((void)smartDrawPoints(a, 0, h));
	CHECK(find(smartDrawPoints(smartMemory<float3>(), w, h).toVector(), w).count == 0);
}

static void testBalls()
{
	const int w = 200, h = 160;
	smartCamera front = fromTheFront();
	auto two = smartOwn<float3>(2);
	auto values = smartOwn<float>(2);
	values = {0, 1};
	Pixels pictures[2];
	for (int order = 0; order < 2; order++) // the closer one hides the other, in any order
	{
		two = std::vector<float3>{make_float3(0, 0, order ? 0.5f : -0.5f), make_float3(0, 0, order ? -0.5f : 0.5f)};
		values = std::vector<float>{order ? 1.0f : 0.0f, order ? 0.0f : 1.0f};
		pictures[order] = smartDrawBalls(two, values, w, h, front, 0.2f, 0, 1).toVector();
	}
	CHECK(same(pictures[0], pictures[1]));
	uchar4 middle = pictures[0][100 + w * 80];
	CHECK(middle.x > 150 && middle.y > 150); // yellow, not black
	Found f = find(pictures[0], w);
	const double radius = 0.2 * smartDetail::eyeOf(front, w, h).focal / 3.5;
	CHECK(fabs(f.count - 3.14159 * radius * radius) < 0.05 * f.count && fabs(f.x - 100) < 1 && fabs(f.y - 80) < 1);
	CHECK(pictures[0][100 + w * (80 - (int)(radius * 0.8))].y > pictures[0][100 + w * (80 + (int)(radius * 0.8))].y); // light from above

	std::vector<float4> far = {make_float4(0, 0, -200, 0), make_float4(0, 0, 50, 0), make_float4(NAN, 0, 0, 0)};
	CHECK(find(smartDrawBalls(smartBorrow(far), w, h, front, 0.02f).toVector(), w).count >= 1); // never smaller than a pixel
	CHECK(find(smartDrawBalls(smartMemory<float3>(), w, h).toVector(), w).count == 0);
	CHECK_ERROR((void)smartDrawBalls(smartBorrow(far), smartOwn<float, smartHost>(2), w, h));
}

static void testVolumes()
{
	const int w = 200, h = 160;
	smartCamera front = fromTheFront();
	auto volume = smartOwn<float>(8, 8, 8);
	std::vector<float> v(512, 0.0f);
	volume = v;
	for (smartVolumeStyle style : {smartGlow, smartSurface, smartVoxels}) // nothing in it
		CHECK(find(smartDrawVolume(volume, w, h, front, style, 0.5f, 0, 1).toVector(), w).count == 0);

	v[6 + 8 * (1 + 8 * 4)] = 1; // one element, to the right and low
	volume = v;
	for (smartVolumeStyle style : {smartGlow, smartSurface, smartVoxels})
	{
		Found f = find(smartDrawVolume(volume, w, h, front, style, 0.5f, 0, 1).toVector(), w);
		CHECK(f.count > 10 && f.x > 115 && f.y > 95);
	}
	Pixels device = smartDrawVolume(volume, w, h, smartCamera(), smartVoxels, 0.5f, 0, 1).toVector();
	CHECK(same(device, smartDrawVolume(smartBorrow<smartHost>(v.data(), 8, 8, 8), w, h, smartCamera(), smartVoxels, 0.5f, 0, 1).toVector()));

	// a full box fills the same pixels in both solid styles
	for (float &x : v) x = 1;
	volume = v;
	Found cube = find(smartDrawVolume(volume, w, h, front, smartVoxels, 0.5f, 0, 1).toVector(), w);
	Found solid = find(smartDrawVolume(volume, w, h, front, smartSurface, 0.5f, 0, 1).toVector(), w);
	CHECK(cube.count == solid.count && cube.count == (cube.right - cube.left + 1) * (cube.bottom - cube.top + 1));
	CHECK(fabs(cube.x - 100) < 1 && fabs(cube.y - 80) < 1);

	// a ball has a round shadow of the right size
	const int n = 48;
	auto ball = smartOwn<float, smartHost>(n, n, n);
	for (int k = 0; k < n; k++) for (int j = 0; j < n; j++) for (int i = 0; i < n; i++)
	{
		float x = (i + 0.5f) / n * 2 - 1, y = (j + 0.5f) / n * 2 - 1, z = (k + 0.5f) / n * 2 - 1;
		ball(i, j, k) = 1 - sqrtf(x * x + y * y + z * z);
	}
	Found round = find(smartDrawVolume(ball, w, h, smartCamera(), smartSurface, 0.5f).toVector(), w);
	const double radius = smartDetail::eyeOf(smartCamera(), w, h).focal * 0.5 / sqrt(16 - 0.25);
	CHECK(fabs((round.right - round.left + 1) / 2.0 - radius) < 1.5 && fabs((round.bottom - round.top + 1) / 2.0 - radius) < 1.5);
	CHECK(fabs(round.count - 3.14159 * radius * radius) < 0.06 * round.count);

	for (float &x : v) x = NAN;
	volume = v;
	for (smartVolumeStyle style : {smartGlow, smartSurface, smartVoxels}) (void)smartDrawVolume(volume, w, h, front, style, 0.5f, 0, 1);
	smartCamera inside = front;
	inside.zoom = 50;
	(void)smartDrawVolume(volume, w, h, inside);
	CHECK_ERROR((void)smartDrawVolume(smartMemory<float>(), w, h));
	CHECK_ERROR((void)smartDrawVolume(smartOwn<float>(2, 2, 2, 2), w, h));
	(void)smartDrawVolume(smartOwn<int>(5), w, h); // 1D is a thin box
}

static void testContours()
{
	auto slope = smartOwn<float>(100, 10);
	std::vector<float> s(1000);
	for (int i = 0; i < 1000; i++) s[i] = (float)(i % 100);
	slope = s;
	Pixels p = smartDrawContours(slope, 400, 40, 4, 0, 99).toVector();
	int lines = 0;
	for (int x = 0; x < 400; x++)
	{
		uchar4 c = p[x + 400 * 20];
		bool line = same(c, make_uchar4(200, 200, 200, 255)) || same(c, make_uchar4(20, 20, 20, 255));
		lines += line;
		if (line) CHECK(abs(x - 100) < 4 || abs(x - 200) < 4 || abs(x - 300) < 4);
		else if (x < 95) CHECK(same(c, smartDetail::colorOf(0.125f, smartHeat)));
	}
	CHECK(lines == 3);
	CHECK(same(p, smartDrawContours(smartBorrow<smartHost>(s.data(), 100, 10), 400, 40, 4, 0, 99).toVector()));
	s[505] = NAN;
	slope = s;
	(void)smartDrawContours(slope, 400, 40);
	CHECK_ERROR((void)smartDrawContours(slope, 400, 40, 0));
	CHECK_ERROR((void)smartDrawContours(smartOwn<float>(4, 4, 4), 400, 40));

	auto picture = smartDrawContours(slope, 40, 30);
	smartSave(picture, "smartDraw_test.png");
	FILE *f = fopen("smartDraw_test.png", "rb");
	CHECK(f != NULL);
	if (f) fclose(f);
	remove("smartDraw_test.png");
	CHECK_ERROR(smartSave(smartMemory<uchar4>(), "smartDraw_test.png"));
}

int main()
{
	try { testPoints(); testBalls(); testVolumes(); testContours(); smartWait(); }
	catch (const std::exception &e) { failures++; printf("FAILED, unexpected error: %s\n", e.what()); }
	printf(failures ? "%d check(s) FAILED\n" : "All drawing tests passed\n", failures);
	return failures ? 1 : 0;
}
