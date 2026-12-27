// Regression tests for Smart CUDA. Needs a GPU and only a few MB of its memory.
#include "smartCuda_lib/smartCuda.h"
#include <vector>

int sumFromSecondFile(int* d, int n);

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { printf("FAILED line %d: %s\n", __LINE__, #cond); failures++; } } while (0)

template <typename T> static std::vector<T> fromDevice(T* d, int n)
{
	std::vector<T> v(n);
	CHECK(smartCopyDevice2Host(&v[0], d, n) == cudaSuccess);
	return v;
}

template <typename T> static T* toDevice(std::vector<T> &v)
{
	T* d = smartArray<T,smartDevice>((int)v.size());
	CHECK(smartCopyHost2Device(d, &v[0], (unsigned int)v.size()) == cudaSuccess);
	return d;
}

__global__ void writeByWrapper(smartArrayWrapper<int,smartDevice> w)
{
	int i = threadIdx.x;
	if (i < w.getlen()) w(i) = i * 3;
}

__global__ void useDefaultStates(float* out) { out[threadIdx.x] = unif_grand<float>(defaultStates, threadIdx.x); }

static void testAllocation()
{
	cudaError_t status = cudaErrorUnknown;
	int* h = smartArray<int,smartHost>(100, status);
	CHECK(status == cudaSuccess);
	h[99] = 5; // was a 0 byte allocation
	CHECK(smartFree(h, smartHost) == cudaSuccess);

	int* d = smartArray<int,smartDevice>(1024, 1024, 8, status);
	CHECK(status == cudaSuccess);
	CHECK(d != NULL);
	smartFree(d, smartDevice);

	d = allocSmartDeviceArray<int>(16, 7, true);
	CHECK(fromDevice(d, 16) == std::vector<int>(16, 7));
	smartFree(d, smartDevice);
	d = seq_allocSmartDeviceArray<int>(4, 4, 10, true, 2);
	std::vector<int> v = fromDevice(d, 16);
	CHECK(v[0] == 10 && v[15] == 40);
	smartFree(d, smartDevice);
	d = seq_allocSmartDeviceArrayAsync<int>(4, 4, 10, true, 2);
	CHECK(fromDevice(d, 16)[15] == 40);
	smartFree(d, smartDevice);
}

static void testCopy()
{
	std::vector<int> a(100, 0), b(100, 7);
	smartArrayWrapper<int,smartHost> A(&a[0], 10, scopeGlobal), B(&b[0], 100, scopeGlobal);
	CHECK(A.copy(B) == cudaSuccess);
	CHECK(a[9] == 7 && a[10] == 0); // must stop at the end of the smaller array
	a.assign(100, 0);
	cudaError_t status = (A = B);
	CHECK(status == cudaSuccess);
	CHECK(a[9] == 7 && a[10] == 0);
	a.assign(100, 0);
	CHECK(A.copy(&b[0], 100, smartHost) == cudaSuccess);
	CHECK(a[9] == 7 && a[10] == 0);

	smartArrayWrapper<int,smartDevice> D(smartArray<int,smartDevice>(100), 100, scopeLocal);
	CHECK((D = B) == cudaSuccess);
	CHECK((D = b) == cudaSuccess); // from a std::vector
	a.assign(100, 0);
	smartArrayWrapper<int,smartHost> A100(&a[0], 100, scopeGlobal);
	CHECK((A100 = D) == cudaSuccess);
	CHECK(a == b);
}

static void testOwnership()
{
	smartArrayWrapper<int,smartDevice> D(smartArray<int,smartDevice>(64), 64, scopeLocal);
	writeByWrapper<<<1, 64>>>(D); // passing by value must not free the data
	CHECK(cudaDeviceSynchronize() == cudaSuccess);
	CHECK(fromDevice(D.inner_ptr(), 64)[63] == 189);

	{
		smartArrayWrapper<int,smartDevice> view;
		view.wrap(D);
		CHECK(view.getlen() == 64);
		D.setViewDim(8, 4);
		view.wrapView(D);
		CHECK(view.getlenX() == 8 && view.getlenY() == 4 && view.getlenZ() == 1);
	}
	CHECK(fromDevice(D.inner_ptr(), 64)[63] == 189); // still alive

	std::vector<int> v(10, 1);
	smartArrayWrapper<int,smartHost> S;
	S.wrapSTL(v);
	S(3) = 9;
	CHECK(v[3] == 9);

	CHECK(smartFree(D) == cudaSuccess);
	CHECK(D.inner_ptr() == NULL);
	CHECK(cudaGetLastError() == cudaSuccess);
}

static void testNavigation()
{
	std::vector<float> a(100);
	for (int i = 0; i < 100; i++) a[i] = i + 0.5f;
	smartArrayWrapper<float,smartHost> A(&a[0], 100, scopeGlobal);
	CHECK(A++ == 1.5f); // was truncated to an int
	CHECK(A[50] == 50.5f);
	A.setViewDim(10, 10);
	CHECK(A.viewAt(3, 2) == 23.5f);
	CHECK(A.vseek4(3, 2, 0, 0) == 23.5f);
	CHECK(A.vpeek4(1, 1) == 34.5f);
	CHECK(A.vseek(10) == 10.5f);
	CHECK(A.vadv(5) == 15.5f);
	CHECK(A.viewAt_1D(42) == 42.5f && A.vpos() == 42);
}

__global__ void peekInKernel(smartArrayWrapper<int,smartDevice> w, int* out)
{
	w.seek4(1, 1);
	out[0] = w.peek4(1, 1);
	out[1] = w.pos();
	w.setViewDim(4, 5);
	w.vseek4(1, 1, 0, 0);
	out[2] = w.vpeek4(1, 1);
}

static void testPeek()
{
	// 4 x 5 x 5 array holding 0..99, with a guard value on each side
	std::vector<float> raw(102, -1.0f);
	for (int i = 0; i < 100; i++) raw[i + 1] = (float)i;
	smartArrayWrapper<float,smartHost> A(&raw[1], 4, 5, 5, scopeGlobal);

	A.seek4(1, 1, 1);
	CHECK(A.peek() == 26 && A.peek(-3) == 22);
	CHECK(A.peek4(1) == 26 && A.peek4(1, 1) == 30 && A.peek4(1, 1, 1) == 50 && A.peek4(-1, -1, 0, 0) == 20);
	CHECK(A.pos() == 25 && A.ix == 1 && A.iy == 1 && A.iz == 1); // peeking changes nothing

	A.setViewDim(10, 10);
	A.vseek4(2, 3, 0, 0);
	CHECK(A.vpeek() == 33 && A.vpeek(-2) == 30 && A.vpeek4(1, 1) == 43 && A.vpeek4(-1, -1) == 21);
	CHECK(A.vpos() == 32 && A.vix == 2 && A.viy == 3);

	printf("6 out of bounds messages expected:\n");
	A.seek(99); A.vseek(99);
	CHECK(A.peek() == 0 && A.peek4(1) == 0 && A.vpeek() == 0 && A.vpeek4(1) == 0);
	A.seek(0); A.vseek(0);
	CHECK(A.peek(-1) == 0 && A.vpeek(-1) == 0);

	std::vector<int> v(20);
	for (int i = 0; i < 20; i++) v[i] = i;
	smartArrayWrapper<int,smartDevice> D(toDevice(v), 4, 5, scopeLocal);
	int* out = smartArray<int,smartDevice>(3);
	peekInKernel<<<1, 1>>>(D, out);
	CHECK(cudaDeviceSynchronize() == cudaSuccess);
	std::vector<int> r = fromDevice(out, 3);
	CHECK(r[0] == 10 && r[1] == 5 && r[2] == 10);
	smartFree(out, smartDevice);
}

template <typename T, class Op> static T reduce(std::vector<T> &v, int blocks, int threads, Op op)
{
	T *d = toDevice(v), *p = smartArray<T,smartDevice>(blocks), *r = smartArray<T,smartDevice>(1);
	smartReduce_kl(r, p, d, v.size(), blocks, threads, op);
	T out = fromDevice(r, 1)[0];
	smartFree(d, smartDevice); smartFree(p, smartDevice); smartFree(r, smartDevice);
	return out;
}

static void testReductions()
{
	CHECK(smartAND<int>()(1, 0) == 0 && smartAND<int>()(1, 1) == 1 && smartOR<int>()(1, 0) == 1);

	int sizes[] = {1, 5, 1000, 100000};
	for (int s = 0; s < 4; s++)
	{
		int n = sizes[s];
		std::vector<int> ones(n, 1), seq(n);
		for (int i = 0; i < n; i++) seq[i] = i - 2;
		CHECK(reduce(ones, 64, 128, smartPlus<int>()) == n);
		CHECK(reduce(ones, 64, 192, smartPlus<int>()) == n); // not a power of two
		CHECK(reduce(seq, 64, 128, smartMax<int>()) == n - 3);
		CHECK(reduce(seq, 64, 128, smartMin<int>()) == -2);
		CHECK(reduce(ones, 64, 128, smartAND<int>()) == 1);
		CHECK(smartReduceHostOnDevice_beta(&ones[0], n, 256, smartPlus<int>()) == n);

		std::vector<int> zeros(n, 0);
		CHECK(reduce(zeros, 64, 128, smartOR<int>()) == 0);
		zeros[n - 1] = 1;
		CHECK(reduce(zeros, 64, 128, smartOR<int>()) == 1);
		ones[n - 1] = 0;
		CHECK(reduce(ones, 64, 128, smartAND<int>()) == 0);

		std::vector<float> halves(n, 0.5f);
		float *d = toDevice(halves), *r = smartArray<float,smartDevice>(1);
		smartBlockReduceSUM(d, r, n);
		CHECK(fromDevice(r, 1)[0] == 0.5f * n);
		smartFree(d, smartDevice);

		std::vector<float> factors(n, 1.0f);
		factors[0] = 1.5f; factors[n - 1] = 2.5f;
		d = toDevice(factors);
		smartBlockReduceMUL(d, r, n);
		CHECK(fromDevice(r, 1)[0] == (n == 1 ? 2.5f : 3.75f));
		smartFree(d, smartDevice); smartFree(r, smartDevice);
	}
	releaseSmartReduceParams((float*)0);
	releaseSmartReduceParamsM((float*)0);

	std::vector<int> ones(5000, 1);
	int* d = toDevice(ones);
	CHECK(sumFromSecondFile(d, 5000) == 5000);
	smartFree(d, smartDevice);
}

template <typename State> static void checkRandom(State* states)
{
	const int n = 10000; // more values than states
	float* d = smartArray<float,smartDevice>(n);
	CHECK(smartRandu(d, n, states) == cudaSuccess);
	std::vector<float> x = fromDevice(d, n);
	CHECK(smartRandu(d, n, states) == cudaSuccess);
	std::vector<float> y = fromDevice(d, n);
	int repeated = 0; double mean = 0;
	for (int i = 0; i < n; i++) { repeated += x[i] == y[i]; mean += x[i] / n; }
	CHECK(repeated < 10);
	CHECK(mean > 0.45 && mean < 0.55);

	CHECK(smartRandr(d, 5.0f, 6.0f, n, states) == cudaSuccess);
	x = fromDevice(d, n);
	bool inRange = true;
	for (int i = 0; i < n; i++) inRange = inRange && x[i] >= 5.0f && x[i] <= 6.0f;
	CHECK(inRange);
	smartFree(d, smartDevice);
}

static void testRandom()
{
	CHECK(initDefaultRand(100, 1234) == cudaSuccess); // fewer states than threads
	CHECK(initDefaultRand_MRG32k(4096, 1234) == cudaSuccess);
	curandState* xorwow = defaultStates;
	curandStateMRG32k3a* mrg = defaultMRG32kstate;
	checkRandom(xorwow);
	checkRandom(mrg);

	float* d = smartArray<float,smartDevice>(64);
	useDefaultStates<<<1, 64>>>(d);
	CHECK(cudaDeviceSynchronize() == cudaSuccess);
	CHECK(fromDevice(d, 64)[0] > 0);
	smartFree(d, smartDevice);

	CHECK(releaseDefaultRand() == cudaSuccess);
	CHECK(releaseDefaultRand_MRG32k() == cudaSuccess);
}

static void testDeviceAndTiming()
{
	smartDeviceManager dev;
	CHECK(dev.autoSelectDevice(deviceMaxMemory) == cudaSuccess);
	CHECK(dev.autoSelectDevice(deviceMaxClock) == cudaSuccess);
	CHECK(dev.autoSelectDevice(deviceNoGraphics) == cudaSuccess);
	CHECK(dev.initializeDevice(0) == cudaSuccess);
	CHECK(dev.synchronize() == cudaSuccess);
	dev.printDeviceInfoFull();

	int sizes[] = {1, 1000, 1000000, 20000000};
	for (int s = 0; s < 4; s++)
	{
		launchConfig lc = getLaunchConfig(sizes[s], 128);
		CHECK((long long)lc.blocks * lc.threads >= sizes[s]);
	}

	smartEvent stopwatch;
	stopwatch.recStart();
	stopwatch.recStop();
	CHECK(stopwatch.printElapsedTime() >= 0);
}

int main()
{
	testDeviceAndTiming();
	testAllocation();
	testCopy();
	testOwnership();
	testNavigation();
	testPeek();
	testReductions();
	testRandom();
	printf(failures ? "%d check(s) FAILED\n" : "All tests passed\n", failures);
	return failures ? 1 : 0;
}
