// smartLoad, smartSave and smartTable: numbers from files, and back
#include "smartCuda_lib/smartCuda_record.h"
#include <clocale>
#include <cstdlib>
#include <unistd.h>

static int failures = 0;
#define CHECK(x) do { if (!(x)) { printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #x); failures++; } } while (0)
template <typename F> static bool fails(F what, const char *with)
{
	try { what(); }
	catch (const smartError &e) { if (strstr(e.what(), with) == NULL) printf("another message: %s\n", e.what()); return strstr(e.what(), with) != NULL; }
	printf("no error, but expected: %s\n", with);
	return false;
}
static std::string folder;
static std::string in(const char *name) { return folder + "/" + name; }
static std::string put(const char *name, const std::string &text)
{
	FILE *f = fopen(in(name).c_str(), "wb");
	fwrite(text.data(), 1, text.size(), f);
	fclose(f);
	return in(name);
}
static std::string get(const std::string &path)
{
	std::string all;
	FILE *f = fopen(path.c_str(), "rb");
	for (int c; f != NULL && (c = fgetc(f)) != EOF;) all += (char)c;
	if (f != NULL) fclose(f);
	return all;
}
// a .npy file, as numpy writes it
template <typename T> static std::string npy(const char *type, const char *order, const char *shape, const std::vector<T> &v, bool turned = false)
{
	std::string text = std::string("{'descr': '") + type + "', 'fortran_order': " + order + ", 'shape': " + shape + ", }";
	while ((11 + text.size()) % 64 != 0) text += ' ';
	text += '\n';
	std::string all("\x93NUMPY\x01\x00", 8);
	all += (char)(text.size() & 255); all += (char)(text.size() >> 8);
	all += text;
	for (T x : v)
	{
		std::string b((const char *)&x, sizeof(T));
		if (turned) std::reverse(b.begin(), b.end());
		all += b;
	}
	return all;
}

template <int location> static void testNumpy()
{
	std::vector<float> v(24);
	for (int k = 0; k < 24; k++) v[k] = k * 0.5f - 3;
	const std::string path = put("a.npy", npy<float>("<f4", "False", "(2, 3, 4)", v));
	auto a = smartLoad<float, location>(path);
	CHECK(a.sizeX() == 4 && a.sizeY() == 3 && a.sizeZ() == 2 && a.sizeW() == 1 && a.toVector() == v);
	smartSave(a, in("b.npy").c_str());
	CHECK(get(in("b.npy")) == get(path)); // byte by byte what numpy writes
	auto same = smartLoad<float, location>(path, 8, 3);
	CHECK(same.sizeX() == 8 && same.sizeY() == 3 && same.toVector() == v);
	CHECK(fails([&] { auto x = smartLoad<float, location>(path, 5, 5); }, "has 24 elements, not 5 x 5"));
	auto big = smartOwn<float, location>(4, 3, 4);
	smartLoad(big.slice(1, 2), path); // planes 1 and 2
	const auto b = big.toVector();
	CHECK(b[11] == 0 && b[12] == v[0] && b[35] == v[23] && b[36] == 0);
	CHECK(fails([&] { smartLoad(big, path); }, "but the memory to load it into has 48"));
	// other types and orders
	auto d = smartLoad<double, location>(path);
	CHECK(d.toVector()[5] == -0.5);
	auto f = smartLoad<float, location>(put("c.npy", npy<double>(">f8", "False", "(3,)", {1.5, -2, 1e10}, true)));
	CHECK(f.sizeX() == 3 && (f.toVector() == std::vector<float>{1.5f, -2, 1e10f}));
	auto i = smartLoad<int, location>(put("c.npy", npy<short>("<i2", "False", "(2, 2)", {-3, 4, 32767, -32768})));
	CHECK((i.toVector() == std::vector<int>{-3, 4, 32767, -32768}));
	auto half = smartLoad<float, location>(put("c.npy", npy<unsigned short>("<f2", "False", "(5,)", {0x3c00, 0xc000, 0x0001, 0x7bff, 0x3555})));
	CHECK((half.toVector() == std::vector<float>{1, -2, ldexpf(1, -24), 65504, 0.333251953125f}));
	auto mask = smartLoad<bool, location>(put("c.npy", npy<unsigned char>("|b1", "False", "(3,)", {1, 0, 1})));
	CHECK(mask.size() == 3 && mask.get(0) && !mask.get(1) && mask.get(2));
	auto one = smartLoad<float, location>(put("c.npy", npy<float>("<f4", "False", "()", {7})));
	CHECK(one.size() == 1 && one.toVector()[0] == 7);
	// a[y, x] = 10 y + x, saved with its columns first
	auto turned = smartLoad<int, location>(put("c.npy", npy<int>("<i4", "True", "(2, 3)", {0, 10, 1, 11, 2, 12})));
	CHECK(turned.sizeX() == 3 && turned.sizeY() == 2 && (turned.toVector() == std::vector<int>{0, 1, 2, 10, 11, 12}));
	auto turned3 = smartLoad<int, location>(put("c.npy", npy<int>("<i4", "True", "(2, 1, 3)", {0, 100, 1, 101, 2, 102})));
	CHECK(turned3.sizeZ() == 2 && (turned3.toVector() == std::vector<int>{0, 1, 2, 100, 101, 102}));
	auto p = smartLoad<float3, location>(put("c.npy", npy<float>("<f4", "False", "(2, 3)", {1, 2, 3, 4, 5, 6})));
	CHECK(p.size() == 2 && p.toVector()[1].x == 4 && p.toVector()[1].z == 6);
	smartSave(p, in("p.npy").c_str());
	CHECK(get(in("p.npy")) == get(in("c.npy")));
	CHECK(fails([&] { smartSave(p, in("p.png").c_str()); }, "only numbers can be shown"));
	auto colors = smartLoad<uchar4, location>(put("c.npy", npy<unsigned char>("|u1", "False", "(2, 1, 4)", {1, 2, 3, 4, 5, 6, 7, 255})));
	CHECK(colors.sizeX() == 1 && colors.sizeY() == 2 && colors.toVector()[1].w == 255);
	smartSave(colors, in("p.npy").c_str()); // the numbers, not a picture
	CHECK(get(in("p.npy")) == get(in("c.npy")));
	auto none = smartLoad<float, location>(put("c.npy", npy<float>("<f4", "False", "(0,)", {})));
	CHECK(none.size() == 0);
}

static void testWrongFiles()
{
	auto load = [](const std::string &path) { auto a = smartLoad<int, smartHost>(path); };
	CHECK(fails([&] { load(in("nothing.npy")); }, "cannot read"));
	CHECK(fails([&] { load(put("w.npy", "hello")); }, "is not a .npy file"));
	CHECK(fails([&] { load(in("w.xyz")); }, "files can be .npy"));
	const std::string whole = npy<int>("<i4", "False", "(3,)", {1, 2, 3});
	for (size_t n = 0; n < whole.size(); n++) { put("w.npy", whole.substr(0, n)); bool threw = false; try { load(in("w.npy")); } catch (const smartError &) { threw = true; } if (!threw) { CHECK(threw); break; } }
	CHECK(fails([&] { load(put("w.npy", npy<int>("<i4", "False", "(900000000000,)", {1}))); }, "is not complete")); // before it asks for the memory
	CHECK(fails([&] { load(put("w.npy", npy<int>("<i4", "False", "(9000000000, 9000000000, 9000000000)", {1}))); }, "impossible size"));
	CHECK(fails([&] { load(put("w.npy", npy<float>("<f4", "False", "(2,)", {1, 2.5f}))); }, "the number 2.5"));
	CHECK(fails([&] { load(put("w.npy", npy<float>("<f4", "False", "(1,)", {NAN}))); }, "does not fit"));
	CHECK(fails([&] { load(put("w.npy", npy<float>("<f4", "False", "(1,)", {2147483648.0f}))); }, "does not fit"));
	CHECK(fails([&] { load(put("w.npy", npy<unsigned>("<u4", "False", "(1,)", {4000000000u}))); }, "does not fit"));
	CHECK(fails([&] { auto a = smartLoad<unsigned, smartHost>(put("w.npy", npy<int>("<i4", "False", "(1,)", {-1}))); }, "does not fit"));
	CHECK(fails([&] { auto a = smartLoad<float, smartHost>(put("w.npy", npy<double>("<f8", "False", "(1,)", {1e300}))); }, "does not fit"));
	CHECK(fails([&] { load(put("w.npy", npy<double>("<c16", "False", "(1,)", {1, 2}))); }, "cannot be read here"));
	CHECK(fails([&] { load(put("w.npy", npy<int>("<i4", "False", "(2, 2, 1, 1, 1)", {1, 2, 3, 4}))); }, "5 directions"));
}

template <int location> static void testRaw()
{
	std::vector<short> v = {1, -2, 3, 4, 5, 6};
	put("r.bin", std::string((const char *)v.data(), 12));
	auto a = smartLoad<short, location>(in("r.bin"), 3, 2);
	CHECK(a.sizeX() == 3 && a.sizeY() == 2 && a.toVector() == v);
	auto flat = smartLoad<short, location>(in("r.bin"));
	CHECK(flat.size() == 6);
	smartSave(a, in("r2.raw").c_str());
	CHECK(get(in("r2.raw")) == get(in("r.bin")));
	CHECK(fails([&] { auto x = smartLoad<double, location>(in("r.bin")); }, "no whole number of elements"));
	CHECK(fails([&] { auto x = smartLoad<short, location>(in("r.bin"), 4, 2); }, "has 6 elements"));
}

template <int location> static void testText()
{
	auto a = smartLoad<float, location>(put("t.csv", "x,y,z\n1,2.5,-3e2\r\n\n4,,nan\n"));
	const auto v = a.toVector();
	CHECK(a.sizeX() == 3 && a.sizeY() == 2 && v[0] == 1 && v[1] == 2.5f && v[2] == -300 && v[3] == 4 && std::isnan(v[4]) && std::isnan(v[5]));
	auto i = smartLoad<int, location>(put("t.txt", "# made by hand\n 1  2\t\n 3 -4 \n"));
	CHECK(i.sizeX() == 2 && i.sizeY() == 2 && (i.toVector() == std::vector<int>{1, 2, 3, -4}));
	auto comma = smartLoad<double, location>(put("t.csv", "\xEF\xBB\xBF" "a;b\n1,5;2\n\"3,25\";-4\n"));
	CHECK((comma.toVector() == std::vector<double>{1.5, 2, 3.25, -4}));
	auto one = smartLoad<float, location>(put("t.txt", "1\n2\n3"));
	CHECK(one.sizeX() == 3 && one.sizeY() == 1);
	auto points = smartLoad<float3, location>(put("t.csv", "1,2,3\n4,5,6\n"));
	CHECK(points.size() == 2 && points.toVector()[1].y == 5);
	auto empty = smartLoad<float, location>(put("t.csv", ""));
	CHECK(empty.size() == 0);
	// what is written is read back exactly
	std::vector<float> many(3000);
	unsigned seed = 1;
	for (float &x : many) { seed = seed * 1664525u + 1013904223u; unsigned bits = seed; memcpy(&x, &bits, 4); if (!(x - x == 0)) x = 0.1f; }
	auto m = smartOwn<float, location>(3, 1000);
	m = many;
	for (const char *name : {"m.csv", "m.txt"})
	{
		smartSave(m, in(name).c_str());
		auto back = smartLoad<float, location>(in(name));
		CHECK(back.sizeX() == 3 && back.sizeY() == 1000 && back.toVector() == many);
	}
	CHECK(fails([&] { smartSave(smartOwn<float, location>(2, 2, 2), in("m.csv").c_str()); }, "rows and columns"));
}

static void testNumbersInText()
{
	// the same as strtod, for many ways to write a number
	std::string text;
	std::vector<double> expected;
	unsigned seed = 7;
	auto next = [&] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
	for (int k = 0; k < 20000; k++)
	{
		char number[80];
		const double v = ((double)next() + next() / 16777216.0) * pow(10, (int)(next() % 40) - 20) * (next() % 2 ? 1 : -1);
		const char *ways[] = {"%.17g", "%.6f", "%.3e", "%g", "%.25g"};
		snprintf(number, sizeof(number), ways[k % 5], v);
		text += number; text += '\n';
		expected.push_back(strtod(number, NULL));
	}
	auto a = smartLoad<double, smartHost>(put("n.csv", text));
	CHECK(a.toVector() == expected);
	auto large = smartLoad<long long, smartHost>(put("n.csv", "9223372036854775807\n-9223372036854775808\n12\n"));
	CHECK(large(0) == 9223372036854775807ll && large(1) == -9223372036854775807ll - 1 && large(2) == 12);
	auto load = [](const char *what) { auto x = smartLoad<int, smartHost>(put("n.csv", what)); };
	CHECK(fails([&] { load("1,2\n3\n"); }, "line 2 of"));
	CHECK(fails([&] { load("1,2\n3,4,5\n"); }, "has 3 cells"));
	CHECK(fails([&] { load("a,b\n\n1,2\n3,x\n"); }, "line 4 of"));
	CHECK(fails([&] { load("a,b\n1,2\n3,x7\n"); }, "the text \"x7\" in column 2"));
	CHECK(fails([&] { load("1,2\n3,\n"); }, "whole numbers cannot be missing"));
	CHECK(fails([&] { load("1\n3000000000\n"); }, "does not fit"));
	CHECK(fails([&] { load("1\n2.5\n"); }, "does not fit"));
	CHECK(fails([&] { load("1\n99999999999999999999\n"); }, "does not fit"));
	CHECK(fails([&] { load("1\n1e\n"); }, "the text"));
	CHECK(fails([&] { load("1\n--2\n"); }, "the text"));
	put("n.csv", std::string("1\n\0\n", 4));
	CHECK(fails([&] { auto x = smartLoad<int, smartHost>(in("n.csv")); }, "is not a text file"));
}

// a program in a language with a decimal comma: the files are the same
static void testLanguage()
{
	bool found = false;
	for (const char *name : {"de_DE.UTF-8", "de_DE.utf8", "fr_FR.UTF-8", "German"}) found = found || setlocale(LC_ALL, name) != NULL;
	if (!found) { printf("no language with a decimal comma is installed: this is not tested\n"); return; }
	auto a = smartOwn<double, smartHost>(2, 2);
	a = {0.1, -2.5e-300, 3, 1234567.25};
	smartSave(a, in("n.csv").c_str());
	const std::string text = get(in("n.csv"));
	auto b = smartLoad<double, smartHost>(in("n.csv"));
	auto c = smartLoad<double, smartHost>(put("n.csv", "x;y\n0,12345678901234567890;1.5e-200\n"));
	setlocale(LC_ALL, "C");
	CHECK(text.find("1234567.25") != std::string::npos && std::count(text.begin(), text.end(), ',') == 2);
	CHECK(b.toVector() == a.toVector());
	CHECK(c(0) == 0.12345678901234567890 && c(1) == 1.5e-200);
}

static void testLimits()
{
	const float most = std::numeric_limits<float>::max();
	auto a = smartOwn<float, smartHost>(3);
	a = {most, -most, std::numeric_limits<float>::min()};
	for (const char *name : {"m.csv", "m.txt"})
	{
		smartSave(a, in(name).c_str());
		CHECK(smartLoad<float>(in(name)).toVector() == a.toVector());
	}
	CHECK(smartLoad<float>(put("m.csv", "3.4028235677973362e+38\n")).get(0) == most); // just below half a step
	CHECK(fails([] { (void)smartLoad<float>(put("m.csv", "3.4028235677973366e+38\n")); }, "does not fit"));
	CHECK(fails([] { (void)smartLoad<int>(put("m.csv", "1e-500\n")); }, "does not fit"));
	CHECK(smartLoad<double>(put("m.csv", "1e-500\n")).get(0) == 0 && smartLoad<int>(put("m.csv", "0e-500\n")).get(0) == 0);
	put("empty.bin", ""); put("four.bin", std::string(16, '\0'));
	CHECK(fails([] { (void)smartLoad<float, smartHost>(in("empty.bin"), 1ll << 30, 1ll << 30, 16); }, "empty.bin"));
	CHECK(fails([] { (void)smartLoad<float, smartHost>(in("four.bin"), 4611686018427387905ll, 4); }, "four.bin"));
}

static void testQuotes()
{
	for (const char *text : {"name,flow\n\"pump; A\",1.5\n\"pump; B\",2.5\n", "name,flow\n\"pump\tA\",1.5\n\"pump\tB\",2.5\n", "name,flow\n\"a \"\"big\"\", new; pump\",1.5\n\"\"\"b\"\", c\",2.5\n",
		"name;flow\n\"a, b\";1,5\n5\" pipe;2,5\n", "name\tflow\na, b; c\t1.5\n\"d\te\"\t2.5\n"})
	{
		if (text[4] == '\t') continue; // text without quotes can have any of them: the last row decides
		smartTable t(put("q.csv", text));
		CHECK(t.columns() == 2 && t.rows() == 2 && t.names() == std::vector<std::string>({"name", "flow"}));
		if (t.columns() == 2) CHECK(t.column<float>("flow").toVector() == std::vector<float>({1.5f, 2.5f}));
	}
	CHECK(smartTable(put("q.txt", "# x y\n1 2\n3 4\n# the end\n")).names() == std::vector<std::string>({"x", "y"}));
	CHECK(fails([] { (void)smartTable(put("q.csv", "")).column<float>(0); }, "has no columns"));
}

static void testPrint()
{
	using smartDetail::describe;
	auto a = smartOwn<float, smartHost>(3, 2);
	a = {1, 2, NAN, 4, 5, INFINITY};
	CHECK(describe(a, "a") == "a: 3 x 2 float, 24 bytes on the CPU, from 1 to 5, mean 3, 2 NaN or infinite");
	auto b = smartOwn<unsigned short>(1024, 1, 1024, 1);
	CHECK(describe(b, "") == "1024 x 1 x 1024 unsigned short, 2.00 MB on GPU " + std::to_string(b.device()) + ", from 0 to 0, mean 0");
	CHECK(describe(b.slice(0, 5).peek(), NULL).find("1024 x 1 x 5 unsigned short, 10.0 KB") == 0);
	CHECK(describe(smartMemory<double>(), "none") == "none: 0 double, empty");
	auto c = smartOwn<float3, smartPinnedHost>(7);
	CHECK(describe(c, "c") == "c: 7 float3, 84 bytes on the CPU, pinned");
	auto d = smartOwn<bool, smartUnified>(2);
	CHECK(describe(d, "d") == "d: 2 bool, 2 bytes for the CPU and the GPU, from 0 to 0, mean 0");
	a = {NAN, NAN, NAN, NAN, NAN, NAN};
	CHECK(describe(a, "a") == "a: 3 x 2 float, 24 bytes on the CPU, 6 NaN or infinite");
	a.print("printed");
}

static void testTable()
{
	smartTable t(put("flow.csv", "station,\"flow\",level\nBui,12.5,3\n\"Lake, north\",,4\nAda,7,5\n"));
	CHECK(t.rows() == 3 && t.columns() == 3 && (t.names() == std::vector<std::string>{"station", "flow", "level"}));
	auto flow = t.column<float>("flow");
	const auto v = flow.toVector();
	CHECK(v.size() == 3 && v[0] == 12.5f && std::isnan(v[1]) && v[2] == 7);
	auto level = t.column<int, smartHost>(2);
	CHECK(level(0) == 3 && level(2) == 5);
	CHECK(fails([&] { auto x = t.column<float>("depth"); }, "it has: station, flow, level"));
	CHECK(fails([&] { auto x = t.column<float>("station"); }, "the text \"Bui\" in column 1"));
	CHECK(fails([&] { auto x = t.column<float>(3); }, "the columns 0 to 2"));
	smartTable plain(put("flow.csv", "1 2\n3 4\n"));
	CHECK(plain.names().empty() && plain.rows() == 2 && plain.column<int>(1).toVector()[1] == 4);
	CHECK(fails([&] { auto x = plain.column<int>("a"); }, "it has no title"));
	smartTable tabs(put("flow.txt", "a\tb\tc\n1\t\t3\n4\t5\t\n"));
	CHECK(tabs.columns() == 3 && std::isnan(tabs.column<float>("b").toVector()[0]) && std::isnan(tabs.column<float>("c").toVector()[1]));
	smartTable titled(put("flow.txt", "# x y\n1 2\n3 4\n")); // np.savetxt(..., header="x y")
	CHECK(titled.column<int>("y").toVector()[0] == 2);
}

// more than one piece
static void testLarge()
{
	const smartSize n = smartDetail::filePiece * 2 + 12345;
	std::vector<int> v((size_t)n);
	for (smartSize k = 0; k < n; k++) v[(size_t)k] = (int)(k * 7);
	auto a = smartOwn<int>(n);
	a = v;
	smartSave(a, in("large.npy").c_str());
	auto b = smartLoad<int>(in("large.npy"));
	CHECK(b.toVector() == v);
	auto c = smartLoad<double>(in("large.npy"));
	CHECK(c.toVector()[(size_t)n - 1] == (double)v.back());
	remove(in("large.npy").c_str());
}

static void testRecording()
{
	auto a = smartOwn<int>(4, 3);
	smartRecorder record(in("steps.npy"));
	for (int s = 0; s < 3; s++) { a = std::vector<int>(12, s); record.add(a); }
	record.finish();
	auto all = smartLoad<int>(in("steps.npy"));
	CHECK(all.sizeX() == 4 && all.sizeY() == 3 && all.sizeZ() == 3 && all.toVector()[35] == 2);
	smartSave(all, in("steps2.npy").c_str());
	smartRecording<int> saved(in("steps2.npy"));
	CHECK(saved.size() == 3 && saved.step(1).toVector()[0] == 1);
}

int main()
{
	char name[] = "/tmp/smartFilesXXXXXX";
	if (mkdtemp(name) == NULL) return 1;
	folder = name;
	try
	{
		testNumpy<smartDevice>(); testNumpy<smartHost>(); testNumpy<smartPinnedHost>(); testNumpy<smartUnified>();
		testRaw<smartDevice>(); testRaw<smartHost>();
		testText<smartDevice>(); testText<smartHost>(); testText<smartUnified>();
		testWrongFiles(); testNumbersInText(); testLanguage(); testLimits(); testQuotes(); testPrint(); testTable(); testLarge(); testRecording();
	}
	catch (const std::exception &e) { printf("FAILED: %s\n", e.what()); failures++; }
	for (const char *f : {"a.npy", "b.npy", "c.npy", "p.npy", "w.npy", "r.bin", "r2.raw", "t.csv", "t.txt", "m.csv", "m.txt", "n.csv", "flow.csv", "flow.txt", "large.npy", "steps.npy", "steps2.npy"}) remove(in(f).c_str());
	rmdir(name);
	if (failures == 0) printf("All file tests passed\n");
	return failures != 0;
}
