// tests of the operators, stack, split, part and resize of pipelines
#include "smartCuda_lib/smartCuda_030.h"
#include <algorithm>
#include <functional>

int failures = 0;
#define CHECK(condition) do { if (!(condition)) { printf("FAILED line %d: %s\n", __LINE__, #condition); failures++; } } while (0)
#define CHECK_ERROR(call) do { bool threw = false; try { call; } catch (const smartError &) { threw = true; } CHECK(threw && #call); } while (0)

smartAnywhere float mixed(float a, float b, float how) { return a * how + b * (1 - how); }
smartAnywhere float2 both(float a, float b) { return make_float2(a, b); }
struct Bigger { smartAnywhere bool operator()(float a, float b) const { return a > b; } };
smartCompute addOne(smartView<float> in, smartView<float, smartWrite> out) 
{
	const smartSize i = smartX(), j = smartY(), k = smartZ();
	if (i < out.sizeX() && j < out.sizeY() && k < out.sizeZ()) out(i, j, k) = in(i, j, k) + 1;
}
smartCompute planes(smartView<float> in, smartView<float, smartWrite> out)
{
	const smartSize i = smartX(), j = smartY(), k = smartZ();
	if (i < out.sizeX() && j < out.sizeY() && k < out.sizeZ()) out(i, j, k) = in(i, j) * (k + 1);
}

typedef std::vector<float> Floats;
bool same(const Floats &a, const Floats &b, float error = 0)
{
	if (a.size() != b.size()) return false;
	for (size_t i = 0; i < a.size(); i++) if (!(fabs(a[i] - b[i]) <= error) && !(a[i] != a[i] && b[i] != b[i])) return false;
	return true;
}

void testOperators()
{
	smartPipeline<float> p;
	auto a = p.input(), b = p.input<float>("b"), c = p.input<float>("c");
	auto n = p.input<int>("n");
	namespace op = smartOps;
	p.add("sum", op::sum, a, b, c);
	p.add("product", op::product, a, b);
	p.add("average", op::average, a, b, c);
	p.add("largest", op::largest, a, b, c);
	p.add("smallest", op::smallest, a, b, c);
	p.add("first", op::first, a, b, c);
	p.add("blend", op::blend, a, b, 0.25f, 0.75f);
	p.add("difference", op::difference, a, b);
	p.add("ratio", op::ratio, a, b);
	p.add("pick", op::pick, n, b, c);
	p.add("scale", op::scale, b, 2.0f);
	p.add("offset", op::scale, b, 2.0f, 1.0f);
	p.add("limit", op::limit, b, 2.5f, 3.5f);
	auto above = p.add("above", op::above, b, 2.5f);
	auto valid = p.add("valid", op::valid, a);
	auto whole = p.add("whole", op::average, n, n);
	auto count = p.add("count", op::sum, n, valid);
	auto text = p.add("convert", op::convert<int>, b);
	auto first = smartOwn<float>(4), second = smartOwn<float>(4), third = smartOwn<float>(4);
	auto numbers = smartOwn<int>(4);
	first = {1, NAN, 3, NAN}; second = {2, 3, 4, 5}; third = {6, 7, NAN, 1}; numbers = {1, 0, 3, 0};
	p.setInput(b, second); p.setInput(c, third); p.setInput(n, numbers);
	p.run(first);
	auto is = [&](const char *name, const Floats &expected) { const bool good = same(p.layer(name).toVector(), expected, 1e-6f); if (!good) printf("%s is wrong\n", name); return good; };
	CHECK(is("sum", {9, NAN, NAN, NAN}) && is("product", {2, NAN, 12, NAN}) && is("average", {3, 5, 3.5f, 3}));
	CHECK(is("largest", {6, 7, 4, 5}) && is("smallest", {1, 3, 3, 1}) && is("first", {1, 3, 3, 5}));
	CHECK(is("blend", {1.75f, 3, 3.75f, 5}) && is("difference", {-1, NAN, -1, NAN}) && is("ratio", {0.5f, NAN, 0.75f, NAN}));
	CHECK(is("pick", {2, 7, 4, 1}) && is("scale", {4, 6, 8, 10}) && is("offset", {5, 7, 9, 11}) && is("limit", {2.5f, 3, 3.5f, 3.5f}));
	CHECK(p.layer(above).toVector() == (std::vector<int>{0, 1, 1, 1}) && p.layer(valid).toVector() == (std::vector<int>{1, 0, 1, 0}));
	CHECK(p.layer(whole).get(2) == 3 && p.layer(count).toVector() == (std::vector<int>{2, 0, 4, 0}) && p.layer(text).get(3) == 5);
	static_assert(std::is_same<decltype(whole), smartLayer<float>>::value && std::is_same<decltype(count), smartLayer<int>>::value && std::is_same<decltype(above), smartLayer<int>>::value, "types");
	CHECK(smartOps::sum((unsigned char)200, (unsigned char)100) == 300);
}

void testFuse()
{
	const smartDetail::Fuse<false> fuse{};
	const smartDetail::Fuse<true> left{};
	CHECK(fabs(fuse(10.0f, 1.0f, 20.0f, 2.0f) - 12) < 1e-5 && fabs(left(10.0f, 1.0f, 20.0f, 2.0f) - sqrt(0.8)) < 1e-6);
	CHECK(fuse(10.0f, 3.0f, NAN, 1.0f) == 10 && left(10.0f, 3.0f, NAN, 1.0f) == 3);        // a missing value
	CHECK(fuse(10.0f, 3.0f, 5.0f, NAN) == 10 && fuse(10.0f, 3.0f, 5.0f, -1.0f) == 10);     // an unknown error
	CHECK(fuse(10.0f, 0.0f, 20.0f, 1.0f) == 10 && left(10.0f, 0.0f, 20.0f, 1.0f) == 0);    // exact
	CHECK(fuse(10.0f, INFINITY, 20.0f, 1.0f) == 20 && fuse(10.0f, 1e-30f, 20.0f, 1e-30f) == 15 && fuse(10.0f, 1e30f, 20.0f, 1e30f) == 15);
	CHECK(fuse(NAN, 1.0f, NAN, 1.0f) != fuse(NAN, 1.0f, NAN, 1.0f) && left(NAN, 1.0f, NAN, 1.0f) != 0);
}

void testOwnFunctions()
{
	smartPipeline<float> p;
	auto b = p.input<float>("b"), one = p.input<float>("one");
	auto how = p.knob("how", 0.5f, 0, 1);
	auto mix = p.add("mix", smartCall<mixed>, p.input(), b, how);
	auto pair = p.add("pair", smartCall<both>, p.input(), b);
	auto bigger = p.add("bigger", Bigger{}, p.input(), b); // bool becomes int
	const float k = 3;
	auto lambda = p.add("lambda", [=] smartAnywhere (float x, float y) { return x * k + y; }, mix, one); // one element, used everywhere
	p.add("chain", smartOps::scale, 10.0f);           // reads the stage before
	p.addVersion("mix", "mean", smartOps::average, p.input(), b);
	p.addVersion("mix", "largest", smartOps::largest, p.input(), b);
	auto a = smartOwn<float>(3, 2), c = smartOwn<float>(3, 2), single = smartOwn<float>(1);
	a = {1, 2, 3, 4, 5, 6}; c = {6, 5, 4, 3, 2, 1}; single = {100};
	p.setInput(b, c); p.setInput(one, single);
	auto result = p.run(a);
	CHECK(result.sizeX() == 3 && result.sizeY() == 2 && result.get(0) == 1105 && p.layer(mix).get(0) == 3.5f);
	CHECK(p.layer(pair).get(2, 1).x == 6 && p.layer(pair).get(2, 1).y == 1 && p.layer(bigger).toVector() == (std::vector<int>{0, 0, 0, 1, 1, 1}));
	how = 1; p.run();
	CHECK(p.layer(mix).toVector() == a.toVector());
	p.chooseVersion("mix", "largest"); p.run();
	CHECK(p.layer(mix).get(0) == 6 && p.layer(mix).get(2) == 4 && p.layer(lambda).get(0) == 118);
	p.chooseVersion("mix", "mean"); p.run();
	CHECK(p.layer(mix).get(1) == 3.5f);
	auto wrong = smartOwn<float>(2, 3);
	p.setInput(b, wrong);
	CHECK_ERROR(p.run());                                  // another shape
	p.setInput(b, c); p.run();
	CHECK_ERROR(p.add("shape", {3, 3}, smartOps::sum, p.input(), b));
}

void testStackAndSplit()
{
	smartPipeline<float> p;
	auto b = p.input<float>("b");
	auto one = p.add("one", addOne, p.input());
	auto all = p.stack("all", p.input(), b, one);
	auto parts = p.split("part", all, 3);
	auto start = p.knob("start", 0, 0, 1);
	auto two = p.part("two", all, start, 2);
	p.add("from part", addOne, parts[1]);
	for (int directions = 1; directions <= 3; directions++) // rows, planes, volumes
	{
		const smartSize n[3] = {4, directions > 1 ? 3 : 1, directions > 2 ? 2 : 1}, count = n[0] * n[1] * n[2];
		auto x = smartOwn<float>(n[0], n[1], n[2]), y = smartOwn<float>(n[0], n[1], n[2]);
		Floats xs(count), ys(count), expected;
		for (int i = 0; i < count; i++) { xs[i] = i; ys[i] = 100 + i; }
		x = xs; y = ys;
		start = 0;
		p.setInput(b, y);
		p.run(x);
		for (int k = 0; k < 3; k++) for (int i = 0; i < count; i++) expected.push_back(k == 0 ? xs[i] : k == 1 ? ys[i] : xs[i] + 1);
		auto stacked = p.layer(all);
		CHECK(stacked.toVector() == expected && (directions == 1 ? stacked.sizeY() : directions == 2 ? stacked.sizeZ() : stacked.sizeW()) == 3);
		CHECK(p.layer(parts[1]).toVector() == ys && p.layer(parts[1]).data() == stacked.data() + count); // not a copy
		CHECK(p.layer(parts[2]).sizeX() == n[0] && p.layer(parts[2]).sizeY() == n[1] && p.layer(parts[2]).sizeZ() == n[2]);
		CHECK(p.layer("from part").get(0) == 101 && p.layer(two).size() == 2 * count && p.layer(two).get(0) == 0);
		start = 1; p.run();
		CHECK(p.layer(two).get(0) == 100);
	}
	auto big = smartOwn<float>(2, 2, 2, 2), other = smartOwn<float>(2, 2, 2, 2);
	p.setInput(b, other);
	CHECK_ERROR(p.run(big));                               // 4D
	auto shorter = smartOwn<float>(5);
	p.setInput(b, shorter);
	CHECK_ERROR(p.run(smartOwn<float>(4)));                // not the same shape
	CHECK_ERROR(p.stack("alone", std::vector<smartLayer<float>>{one}));
	CHECK_ERROR(p.enable("all", false));

	smartPipeline<float> several; // one kernel with three outputs
	auto made = several.add("made", {0, 0, 3}, planes);
	auto out = several.split("out", made, 3);
	auto uneven = smartOwn<float>(2, 2);
	uneven = {1, 2, 3, 4};
	several.add("total", smartOps::sum, out[0], out[1], out[2]);
	CHECK(several.run(uneven).toVector() == (Floats{6, 12, 18, 24}) && several.layer("out 2").get(3) == 12);
	several.run(several.layer(out[1]));                    // a part as the next input
	CHECK(several.layer("total").toVector() == (Floats{12, 24, 36, 48}));
	several.split("no", made, 2);
	CHECK_ERROR(several.run(uneven));
}

template <int... i, typename P, typename L> auto addMany(P &p, const L &from, std::integer_sequence<int, i...>) { return p.add("many", smartOps::sum, ((void)i, from[i])...); }
void testManyLayers()
{
	smartPipeline<float> p;
	std::vector<smartLayer<float>> layers;
	for (int i = 0; i < 300; i++) layers.push_back(p.add(("s" + std::to_string(i)).c_str(), smartOps::scale, p.input(), (float)i));
	auto many = addMany(p, layers, std::make_integer_sequence<int, 90>());
	auto stacked = p.stack("stack", layers);               // no limit
	auto parts = p.split("back", stacked, 300);
	auto a = smartOwn<float>(8, 2);
	a = Floats(16, 1.0f);
	p.run(a);
	CHECK(p.layer(many).get(7, 1) == 89 * 90 / 2 && p.layer(stacked).sizeZ() == 300 && p.layer(stacked).get(3, 1, 299) == 299 && p.layer(parts[123]).get(0) == 123);
}

void testJoin()
{
	for (int direction = 0; direction < 4; direction++) // three layers with other sizes in this direction
	{
		smartPipeline<int> p;
		auto b = p.input<int>("b"), c = p.input<int>("c");
		std::vector<smartLayer<int>> layers = {p.input(), b, c};
		auto one = direction == 0 ? p.joinX("one", layers[0], b, c) : direction == 1 ? p.joinY("one", layers[0], b, c) : direction == 2 ? p.joinZ("one", layers[0], b, c) : p.joinW("one", layers[0], b, c);
		auto two = direction == 0 ? p.joinX("two", layers) : direction == 1 ? p.joinY("two", layers) : direction == 2 ? p.joinZ("two", layers) : p.joinW("two", layers);
		smartMemory<int> data[3];
		smartMemory<int, smartHost> host[3];
		int value = 0;
		for (int k = 0; k < 3; k++)
		{
			smartSize n[4] = {5, 4, 3, 2};
			n[direction] = 1 + 2 * k;
			auto h = smartOwn<int, smartHost>(n[0], n[1], n[2], n[3]);
			for (int i = 0; i < h.size(); i++) h(i) = value++;
			auto d = smartOwn<int>(n[0], n[1], n[2], n[3]);
			d = h;
			swap(host[k], h);
			swap(data[k], d);
		}
		p.setInput(b, data[1]);
		p.setInput(c, data[2]);
		p.run(data[0]);
		auto joined = smartOwn<int, smartHost>(p.layer(one).sizeX(), p.layer(one).sizeY(), p.layer(one).sizeZ(), p.layer(one).sizeW());
		joined = p.layer(one);
		const smartSize total[4] = {joined.sizeX(), joined.sizeY(), joined.sizeZ(), joined.sizeW()}, usual[4] = {5, 4, 3, 2};
		for (int d = 0; d < 4; d++) CHECK(total[d] == (d == direction ? 9 : usual[d]));
		int wrong = 0;
		smartSize i[4];
		for (i[3] = 0; i[3] < total[3]; i[3]++) for (i[2] = 0; i[2] < total[2]; i[2]++) for (i[1] = 0; i[1] < total[1]; i[1]++) for (i[0] = 0; i[0] < total[0]; i[0]++)
		{
			smartSize from[4] = {i[0], i[1], i[2], i[3]};
			const int k = i[direction] < 1 ? 0 : i[direction] < 4 ? 1 : 2; // they start at 0, 1 and 4
			from[direction] -= k * k;
			wrong += joined(i[0], i[1], i[2], i[3]) != host[k](from[0], from[1], from[2], from[3]);
		}
		CHECK(wrong == 0 && p.layer(two).toVector() == p.layer(one).toVector());
		auto other = smartOwn<int>(7, 7, 7, 7);
		p.setInput(b, other);
		CHECK_ERROR(p.run(data[0]));
		CHECK_ERROR(p.joinX("alone", std::vector<smartLayer<int>>{b}));
		CHECK_ERROR(p.enable("one", false));
	}
}

void testBlend()
{
	smartPipeline<float> p;
	auto a = p.input(), b = p.input<float>("b"), w = p.input<float>("w"), v = p.input<float>("v");
	p.add("one", smartOps::blend, a, b, w);                 // a * w + b * (1 - w), for each element
	p.add("both", smartOps::blend, a, b, w, v);
	p.add("three", smartOps::blend, a, b, b, w, v);         // the third gets 1 - w - v
	p.add("number", smartOps::blend, a, b, 0.25f);
	auto how = p.knob("how", 0.25f, 0, 1);
	p.add("knob", smartOps::blend, a, b, how);
	auto x = smartOwn<float>(2, 2), y = smartOwn<float>(2, 2), wx = smartOwn<float>(2, 2), wy = smartOwn<float>(2, 2);
	x = {10, 10, 10, NAN}; y = {20, 20, NAN, 20}; wx = {0, 0.25f, 0.5f, 0.5f}; wy = {2, 0.5f, 0.5f, 0.25f};
	p.setInput(b, y); p.setInput(w, wx); p.setInput(v, wy);
	p.run(x);
	auto is = [&](const char *name, const Floats &expected) { const bool good = same(p.layer(name).toVector(), expected, 1e-5f); if (!good) printf("%s is wrong\n", name); return good; };
	CHECK(is("one", {20, 17.5f, 10, 20}) && is("both", {40, 12.5f, 10, 15}) && is("three", {20, 17.5f, 10, 20}));
	CHECK(is("number", {17.5f, 17.5f, 10, 20}) && is("knob", {17.5f, 17.5f, 10, 20}));
}

void testMath()
{
	smartPipeline<float> p;
	auto a = p.input(), b = p.input<float>("b");
	auto n = p.input<int>("n");
	namespace op = smartOps;
	p.add("saxpy", op::saxpy, a, b, 3.0f);
	p.add("abs", op::abs, a); p.add("sqrt", op::sqrt, b); p.add("exp", op::exp, a); p.add("log", op::log, b);
	p.add("sin", op::sin, a); p.add("cos", op::cos, a); p.add("pow", op::pow, b, 2); p.add("root", op::sqrt, n);
	auto whole = p.add("whole", op::abs, n);
	auto x = smartOwn<float>(3), y = smartOwn<float>(3);
	auto z = smartOwn<int>(3);
	x = {-1, 0, 2}; y = {1, 4, 9}; z = {4, 16, 25};
	p.setInput(b, y); p.setInput(n, z);
	p.run(x);
	auto is = [&](const char *name, const Floats &expected) { const bool good = same(p.layer(name).toVector(), expected, 1e-5f); if (!good) printf("%s is wrong\n", name); return good; };
	CHECK(is("saxpy", {-2, 4, 15}) && is("abs", {1, 0, 2}) && is("sqrt", {1, 2, 3}) && is("pow", {1, 16, 81}) && is("root", {2, 4, 5}));
	CHECK(is("exp", {0.36787944f, 1, 7.3890561f}) && is("log", {0, 1.3862944f, 2.1972246f}) && is("sin", {-0.84147098f, 0, 0.90929743f}) && is("cos", {0.54030231f, 1, -0.41614684f}));
	CHECK(p.layer(whole).get(2) == 25);
}

template <typename T> void testMatrices()
{
	// columns and rows of a, columns of b, and how many matrices of both
	const int sizes[][7] = {{3, 2, 4, 1, 1, 1, 1}, {1, 5, 3, 1, 1, 1, 1}, {7, 1, 1, 1, 1, 1, 1}, {40, 33, 21, 3, 1, 3, 1}, {5, 6, 7, 2, 3, 1, 1}, {5, 6, 7, 1, 1, 2, 3}, {130, 70, 90, 1, 1, 1, 1}};
	for (const auto &s : sizes)
	{
		smartPipeline<T> p;
		auto second = p.template input<T>("second");
		auto c = p.multiply("c", p.input(), second);
		auto t = p.transpose("t", c);
		auto back = p.transpose("back", t);
		auto a = smartOwn<T, smartHost>(s[0], s[1], s[3], s[4]), b = smartOwn<T, smartHost>(s[2], s[0], s[5], s[6]);
		for (int i = 0; i < a.size(); i++) a(i) = (T)(i * 7919 % 13 - 6);
		for (int i = 0; i < b.size(); i++) b(i) = (T)(i * 104729 % 11 - 5);
		p.setInput(second, b);
		p.run(a);
		const auto result = p.layer(c), turned = p.layer(t);
		const std::vector<T> v = result.toVector(), u = turned.toVector();
		const int nz = std::max(s[3], s[5]), nw = std::max(s[4], s[6]);
		CHECK(result.sizeX() == s[2] && result.sizeY() == s[1] && result.sizeZ() == nz && result.sizeW() == nw && turned.sizeX() == s[1] && turned.sizeY() == s[2]);
		int wrong = 0;
		for (int w = 0; w < nw; w++) for (int z = 0; z < nz; z++) for (int y = 0; y < s[1]; y++) for (int x = 0; x < s[2]; x++)
		{
			T sum = 0; // small whole numbers, so also float is exact
			for (int k = 0; k < s[0]; k++) sum += a(k, y, s[3] == 1 ? 0 : z, s[4] == 1 ? 0 : w) * b(x, k, s[5] == 1 ? 0 : z, s[6] == 1 ? 0 : w);
			const int plane = s[1] * s[2] * (z + nz * w);
			wrong += v[x + s[2] * y + plane] != sum || u[y + s[1] * x + plane] != sum;
		}
		CHECK(wrong == 0 && p.layer(back).toVector() == v);
	}
	smartPipeline<T> p; // matrix times vector, and dot
	auto v = p.template input<T>("v");
	auto c = p.multiply("c", p.input(), v);
	auto d = p.dot("d", c, c);
	auto unit = p.add("unit", smartOps::ratio, c, d);
	auto m = smartOwn<T>(3, 2), w = smartOwn<T>(3), wrong = smartOwn<T>(4);
	m = {1, 2, 3, 4, 5, 6}; w = {1, 0, 2};
	p.setInput(v, w);
	p.run(m);
	CHECK(p.layer(c).toVector() == (std::vector<T>{7, 16}) && p.layer(c).sizeX() == 2 && p.layer(d).size() == 1 && p.layer(d).get(0) == 305);
	CHECK(fabs(p.layer(unit).get(1) - 16.0 / 305) < 1e-6);
	p.setInput(v, wrong);
	CHECK_ERROR(p.run(m));
}
void testDot()
{
	for (int count : {1, 127, 16384, 16385, 3000001})
	{
		smartPipeline<int> p;
		auto numbers = p.add("numbers", smartOps::convert<float>, p.input());
		auto whole = p.dot("whole", p.input(), p.input());
		auto real = p.dot("real", numbers, numbers);
		static_assert(std::is_same<decltype(whole), smartLayer<long long>>::value && std::is_same<decltype(real), smartLayer<float>>::value, "types");
		auto a = smartOwn<int>(count);
		std::vector<int> v(count);
		long long expected = 0;
		for (int i = 0; i < count; i++) { v[i] = i % 1000 - 300; expected += (long long)v[i] * v[i]; }
		a = v;
		p.run(a);
		p.run(a);
		CHECK(p.layer(whole).get(0) == expected && p.layer(real).get(0) == (float)expected);
	}
	smartPipeline<float> p;
	auto b = p.input<float>("b");
	p.dot("d", p.input(), b);
	auto x = smartOwn<float>(4), y = smartOwn<float>(5);
	p.setInput(b, y);
	CHECK_ERROR(p.run(x));
}

// the same as resizeKernel, written in the simplest way
double at(const Floats &v, const smartSize *n, const smartSize *m, const smartSize *i, bool nearest)
{
	double sum = 0, weights = 0;
	smartSize k[4];
	for (k[3] = 0; k[3] < n[3]; k[3]++) for (k[2] = 0; k[2] < n[2]; k[2]++) for (k[1] = 0; k[1] < n[1]; k[1]++) for (k[0] = 0; k[0] < n[0]; k[0]++)
	{
		double w = 1;
		for (int d = 0; d < 4; d++)
		{
			const double step = (double)n[d] / m[d], middle = (i[d] + 0.5) * step;
			if (n[d] == m[d]) w *= k[d] == i[d];
			else if (nearest) w *= k[d] == (smartSize)middle;
			else if (m[d] < n[d]) w *= std::max(0.0, std::min(k[d] + 1.0, (i[d] + 1) * step) - std::max((double)k[d], i[d] * step));
			else w *= std::max(0.0, 1 - fabs(std::min(std::max(middle - 0.5, 0.0), n[d] - 1.0) - k[d]));
		}
		if (w > 1e-9) { sum += w * v[k[0] + n[0] * (k[1] + n[1] * (k[2] + n[2] * k[3]))]; weights += w; }
	}
	return sum / weights;
}
void testResize()
{
	const smartSize shapes[][8] = {{7, 1, 1, 1, 3, 1, 1, 1}, {5, 1, 1, 1, 12, 1, 1, 1}, {6, 4, 1, 1, 3, 9, 1, 1}, {9, 7, 5, 1, 4, 7, 11, 1}, {4, 3, 5, 6, 6, 2, 5, 3}, {1, 1, 1, 1, 4, 4, 1, 1}, {100, 80, 1, 1, 1, 1, 1, 1}};
	for (const auto &s : shapes)
	{
		smartPipeline<float> p;
		auto like = p.input<int>("like");
		auto smooth = p.resize("smooth", p.input(), {s[4], s[5], s[6], s[7]});
		auto nearest = p.resize("nearest", p.input(), like, smartNearest);
		auto same = p.resize("same", p.input(), {0, 0, 0, 0});
		auto in = smartOwn<float>(s[0], s[1], s[2], s[3]);
		auto shape = smartOwn<int>(s[4], s[5], s[6], s[7]);
		Floats v(in.size());
		for (size_t i = 0; i < v.size(); i++) v[i] = (float)((i * 7919) % 101);
		in = v;
		p.setInput(like, shape);
		p.run(in);
		const Floats a = p.layer(smooth).toVector(), b = p.layer(nearest).toVector();
		CHECK(p.layer(same).toVector() == v && (smartSize)a.size() == shape.size() && a.size() == b.size());
		double worst = 0, wrong = 0;
		smartSize i[4], k = 0;
		for (i[3] = 0; i[3] < s[7]; i[3]++) for (i[2] = 0; i[2] < s[6]; i[2]++) for (i[1] = 0; i[1] < s[5]; i[1]++) for (i[0] = 0; i[0] < s[4]; i[0]++, k++)
		{
			worst = std::max(worst, fabs(a[k] - at(v, s, s + 4, i, false)));
			wrong = std::max(wrong, fabs(b[k] - at(v, s, s + 4, i, true)));
		}
		CHECK(worst < 1e-4 && wrong == 0);
	}
	smartPipeline<float> p; // missing values are left out, whole numbers are rounded
	auto n = p.input<int>("n");
	auto c = p.input<uchar4>("c");
	p.resize("half", p.input(), {2});
	auto whole = p.resize("whole", n, {1});
	auto colors = p.resize("colors", c, {4}, smartNearest);
	auto a = smartOwn<float>(4);
	auto b = smartOwn<int>(2);
	auto d = smartOwn<uchar4>(2);
	a = {1, NAN, NAN, NAN}; b = {1, 2}; d = {make_uchar4(1, 2, 3, 4), make_uchar4(5, 6, 7, 8)};
	p.setInput(n, b); p.setInput(c, d);
	p.run(a);
	CHECK(same(p.layer("half").toVector(), {1, NAN}) && p.layer(whole).get(0) == 2 && p.layer(colors).get(3).w == 8);
	CHECK_ERROR(p.resize("smooth colors", c, {4}));
	CHECK_ERROR(p.enable("half", false));
}

void testDevicesAndCompare()
{
	smartPipeline<float> p;
	auto x = p.add("x", smartOps::scale, p.input(), 2.0f), y = p.add("y", smartOps::scale, p.input(), 3.0f);
	auto all = p.stack("all", x, y);
	auto parts = p.split("part", all, 2);
	auto sum = p.add("sum", smartOps::sum, parts[0], parts[1]);
	p.addVersion("sum", "difference", smartOps::difference, parts[1], parts[0]);
	if (smartDeviceCount() > 1) { p.useDevice("y", 1); p.useDevice("part 1", 1); }
	auto a = smartOwn<float>(1000, 10);
	a = Floats(10000, 1.0f);
	for (int i = 0; i < 3; i++) { p.run(a); CHECK(p.layer(sum).get(999, 9) == 5); }
	const auto before = p.settings();
	p.chooseVersion("sum", "difference");
	const smartChange change = p.compare(before, "sum");
	CHECK(change.largest == 4 && change.different == 10000 && p.layer(sum).get(0) == 1);
	CHECK(p.graph().find("part 1") != std::string::npos);
}

int main()
{
	try
	{
		testOperators(); testFuse(); testOwnFunctions(); testStackAndSplit(); testManyLayers(); testJoin(); testBlend(); testMath(); testMatrices<float>(); testMatrices<int>(); testMatrices<double>(); testDot(); testResize(); testDevicesAndCompare();
		smartWait();
	}
	catch (const std::exception &e) { printf("FAILED: %s\n", e.what()); failures++; }
	printf(failures == 0 ? "all operator tests passed\n" : "%d operator tests failed\n", failures);
	return failures != 0;
}
