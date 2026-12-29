// smartRecorder and smartRecording: saving steps in the background, and reading them back
#include "smartCuda_lib/smartCuda_record.h"
#include <cstdlib>
#include <unistd.h>

static int failures = 0;
#define CHECK(x) do { if (!(x)) { printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #x); failures++; } } while (0)
template <typename F> static bool fails(F what, const char *with)
{
	try { what(); return false; }
	catch (const smartError &e) { if (strstr(e.what(), with) == NULL) printf("another message: %s\n", e.what()); return strstr(e.what(), with) != NULL; }
}
static std::string folder;
static std::string in(const char *name) { return folder + "/" + name; }

smartCompute nextStep(smartView<int, smartWrite> a, int step)
{
	const smartSize i = smartX(), j = smartY();
	if (i < a.sizeX() && j < a.sizeY()) a(i, j) = (int)(step * 1000000 + i + a.sizeX() * j);
}

// each step must be what it was at add(), although the array changes right after it
static void testManySteps(smartWhenFull whenFull, int queue)
{
	const int w = 300, h = 200, steps = 150;
	auto a = smartOwn<int>(w, h);
	const std::string path = in("many.npy");
	smartRecorder record(path, whenFull, queue);
	std::vector<int> kept;
	for (int s = 0; s < steps; s++)
	{
		smartLaunch(nextStep, a.shape(), a, s);
		if (record.add(a)) kept.push_back(s);
	}
	record.finish();
	CHECK(record.size() == (long long)kept.size() && record.size() + record.skipped() == steps && record.size() > 0);
	CHECK(whenFull == smartSkipIfFull || record.skipped() == 0);

	smartRecording<int> saved(path);
	CHECK(saved.size() == (long long)kept.size() && saved.sizeX() == w && saved.sizeY() == h && saved.sizeZ() == 1);
	int wrong = 0;
	for (long long k = saved.size() - 1; k >= 0; k -= 7) // also backwards
	{
		const std::vector<int> v = saved.step(k).toVector();
		for (int i = 0; i < w * h; i++) wrong += v[i] != kept[k] * 1000000 + i;
	}
	CHECK(wrong == 0);
	CHECK(saved.step(0).data() == saved.step(saved.size() - 1).data()); // the same memory, for pages
	CHECK(fails([&] { saved.step(saved.size()); }, "has the steps"));
	CHECK(fails([&] { smartRecording<float> other(path); }, "<i4"));
	CHECK(fails([&] { record.add(a); }, "is finished"));
}

template <typename T, int location> static void testType(const char *type, const char *shape, smartMemory<T, location> a)
{
	const std::string path = in("type.npy");
	smartRecorder record(path);
	record.add(a);
	record.add(a);
	record.finish();
	FILE *f = fopen(path.c_str(), "rb");
	char header[257] = "";
	CHECK(fread(header, 1, 256, f) == 256 && header[255] == '\n');
	fseek(f, 0, SEEK_END);
	CHECK(ftell(f) == 256 + 2 * (long)(a.size() * sizeof(T)));
	fclose(f);
	const std::string text(header + 10, 246);
	CHECK(text.find(std::string("'descr': '") + type + "', 'fortran_order': False, 'shape': (2, " + shape + "), }") != std::string::npos);
	smartRecording<T> saved(path);
	const std::vector<T> before = a.toVector(), after = saved.step(1).toVector();
	CHECK(before.size() == after.size() && memcmp(before.data(), after.data(), before.size() * sizeof(T)) == 0);
	CHECK(saved.sizeX() == a.sizeX() && saved.sizeY() == a.sizeY() && saved.sizeZ() == a.sizeZ() && saved.sizeW() == a.sizeW());
}
template <typename T, int location> static smartMemory<T, location> bytes(smartSize x, smartSize y = 1, smartSize z = 1, smartSize w = 1)
{
	std::vector<T> v((size_t)(x * y * z * w));
	for (size_t i = 0; i < v.size() * sizeof(T); i++) ((unsigned char *)v.data())[i] = (unsigned char)(i * 7 % 251);
	auto a = smartOwn<T, location>(x, y, z, w);
	a = v;
	return a;
}

static void testNumbers()
{
	{
		smartRecorder times(in("times.npy"));
		for (int k = 0; k < 100; k++) times.add(k * 0.5);
	} // finishes by itself
	smartRecording<double> saved(in("times.npy"));
	CHECK(saved.size() == 100 && saved.step(7).get(0) == 3.5 && saved.sizeX() == 1);
}

static void testErrors()
{
	auto a = smartOwn<float>(8, 8), other = smartOwn<float>(8, 9);
	auto whole = smartOwn<int>(8, 8);
	auto onCpu = smartOwn<float, smartHost>(8, 8);
	CHECK(fails([&] { smartRecorder record(in("no/such.npy")); record.add(a); }, "cannot write"));
	CHECK(fails([&] { smartRecorder record(in("a.npy"), smartWaitIfFull, 0); }, "queue"));
	smartRecorder record(in("a.npy"));
	record.add(a);
	CHECK(fails([&] { record.add(other); }, "has steps of 8 x 8"));
	CHECK(fails([&] { record.add(whole); }, "another type"));
#ifdef SMART_CUDA
	CHECK(fails([&] { record.add(onCpu); }, "same GPU"));
#endif
	record.finish();
	CHECK(smartRecording<float>(in("a.npy")).size() == 1);
	CHECK(fails([&] { smartRecording<float> none(in("none.npy")); }, "cannot read"));
	FILE *f = fopen(in("text.npy").c_str(), "w");
	fprintf(f, "this is only text, and nothing else");
	fclose(f);
	CHECK(fails([&] { smartRecording<float> text(in("text.npy")); }, "is not a .npy file"));
	if (access("/dev/full", W_OK) == 0) // a full disk
		CHECK(fails([&] { smartRecorder full("/dev/full"); for (int k = 0; k < 100; k++) full.add(a); full.finish(); }, "No space left"));

	// a program that was stopped: the last step is not complete
	CHECK(truncate(in("many.npy").c_str(), 256 + 300 * 200 * 4 * 5 / 2) == 0);
	CHECK(smartRecording<int>(in("many.npy")).size() == 2);
}

// as numpy writes it: a shorter header, and version 2
static void testNumpyFiles()
{
	for (int version = 1; version <= 2; version++)
	{
		std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (3, 2, 4), }";
		const size_t before = version == 1 ? 10 : 12;
		while ((before + header.size() + 1) % 64 != 0) header += ' ';
		header += '\n';
		FILE *f = fopen(in("numpy.npy").c_str(), "wb");
		fwrite("\x93NUMPY", 1, 6, f);
		const unsigned char rest[6] = {(unsigned char)version, 0, (unsigned char)header.size(), 0, 0, 0};
		fwrite(rest, 1, before - 6, f);
		fwrite(header.data(), 1, header.size(), f);
		for (int k = 0; k < 24; k++) { const float v = (float)k; fwrite(&v, 4, 1, f); }
		fclose(f);
		smartRecording<float> saved(in("numpy.npy"));
		CHECK(saved.size() == 3 && saved.sizeX() == 4 && saved.sizeY() == 2 && saved.step(2).get(1, 1) == 21);
	}
}

int main()
try
{
	char name[] = "/tmp/smartRecordXXXXXX";
	if (mkdtemp(name) == NULL) { printf("FAILED: no folder in /tmp\n"); return 1; }
	folder = name;
	testManySteps(smartSkipIfFull, 1);
	testManySteps(smartWaitIfFull, 1);
	testManySteps(smartWaitIfFull, 4);
	testType("<f4", "5,", bytes<float, smartDevice>(5));
	testType("<f8", "3, 5,", bytes<double, smartDevice>(5, 3));
	testType("<f4", "2, 3, 5,", bytes<float, smartHost>(5, 3, 2));
	testType("<i4", "4, 2, 3, 5,", bytes<int, smartUnified>(5, 3, 2, 4));
	testType("|u1", "3, 5,", bytes<unsigned char, smartPinnedHost>(5, 3));
	testType("|u1", "3, 5, 4,", bytes<uchar4, smartDevice>(5, 3));
	testType("<f4", "7, 3,", bytes<float3, smartDevice>(7));
	testType("<u2", "7,", bytes<unsigned short, smartDevice>(7));
	testNumbers();
	testNumpyFiles();
	testErrors();
	for (const char *file : {"many.npy", "type.npy", "times.npy", "a.npy", "text.npy", "numpy.npy"}) remove(in(file).c_str());
	CHECK(rmdir(name) == 0);
	printf(failures == 0 ? "All tests with recordings passed\n" : "%d FAILED\n", failures);
	return failures != 0;
}
catch (const std::exception &e) { printf("FAILED: %s\n", e.what()); return 1; }
