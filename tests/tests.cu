// Regression tests for Smart CUDA. Needs a GPU and only a few MB of its memory.
#include "smartCuda_lib/smartCuda.h"
#include <vector>

int sumFromSecondFile(int* d, int n);
cudaError_t randomFromSecondFile(float* d, int n);
float initAgainInSecondFile(curandState** states);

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

__global__ void addOneInKernel(smartArrayWrapper<int,smartDevice> w) { if (threadIdx.x < w.getlen()) w(threadIdx.x) += 1; }

// memory that Smart CUDA did not allocate: every way of letting go of the wrapper must leave it alone
template <int loc> static void borrow(int* d, int n)
{
	typedef smartArrayWrapper<int,loc> W;
	__clean_globals = ON;
	{
		W a(d, n, scopeBorrowed), b(d, 4, n / 4, scopeBorrowed), c(d, 2, 2, n / 4, scopeBorrowed), e(d, 2, 2, 2, n / 8, scopeBorrowed);
		CHECK(a.getlen() == n && a.getlenY() == 1 && b.getlenY() == n / 4 && c.getlenZ() == n / 4 && e.getlenW() == n / 8);
		W k((const int*)d, n, scopeBorrowed), w;
		w.wrap(d, n, scopeBorrowed);
		w.wrap(d, 4, n / 4, scopeBorrowed);
		w.wrap((const int*)d, n, scopeBorrowed);
		w.wrap(a);
		w.wrapView(a);
		CHECK(b.destroy() == cudaSuccess && b.inner_ptr() == NULL && b.getlen() == 1);
		CHECK(smartFree(c) == cudaSuccess && c.inner_ptr() == NULL);
	}
	__clean_globals = OFF;
	CHECK(cudaGetLastError() == cudaSuccess);
}

static void testBorrowed()
{
	const int n = 64;
	int onStack[n], *withNew = new int[n], *withMalloc = (int*)malloc(n * sizeof(int)), *device, *pinned, *managed;
	std::vector<int> v(n, 3);
	CHECK(cudaMalloc((void**)&device, n * sizeof(int)) == cudaSuccess);
	CHECK(cudaMallocHost((void**)&pinned, n * sizeof(int)) == cudaSuccess);
	CHECK(cudaMallocManaged((void**)&managed, n * sizeof(int)) == cudaSuccess);
	for (int i = 0; i < n; i++) onStack[i] = withNew[i] = withMalloc[i] = pinned[i] = managed[i] = i;

	borrow<smartHost>(onStack, n);
	borrow<smartHost>(withNew, n);
	borrow<smartHost>(withMalloc, n);
	borrow<smartPinnedHost>(pinned, n);
	borrow<smartDevice>(device, n);
	borrow<smartDevice>(managed, n);
	__clean_globals = ON;
	{ smartArrayWrapper<int,smartHost> w; w.wrapSTL(v); }
	__clean_globals = OFF;

	// all of it is still there and usable
	{
		smartArrayWrapper<int,smartDevice> D(device, n, scopeBorrowed), P(pinned, n, scopeBorrowed), M(managed, n, scopeBorrowed);
		smartArrayWrapper<int,smartHost> H(onStack, n, scopeBorrowed), N(withNew, n, scopeBorrowed);
		CHECK((D = H) == cudaSuccess);
		addOneInKernel<<<1, 64>>>(D);
		addOneInKernel<<<1, 64>>>(P);
		addOneInKernel<<<1, 64>>>(M);
		CHECK(cudaDeviceSynchronize() == cudaSuccess);
		CHECK((N = D) == cudaSuccess);
	}
	CHECK(onStack[63] == 63 && withNew[63] == 64 && withMalloc[63] == 63 && pinned[63] == 64 && managed[63] == 64 && v[63] == 3);
	delete[] withNew;
	free(withMalloc);
	CHECK(cudaFree(device) == cudaSuccess && cudaFreeHost(pinned) == cudaSuccess && cudaFree(managed) == cudaSuccess);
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

__global__ void moveInKernel(smartArrayWrapper<int,smartDevice> w, int* out)
{
	w.seek4(3, 1);
	out[0] = w.adv(1);
	out[1] = (int)w.ix;
	out[2] = (int)w.iy;
	out[3] = w.prevY();
}

static void testMoves()
{
	// 4 x 5 x 5 array holding 0..99, with a guard value on each side
	std::vector<int> raw(102, -1);
	for (int i = 0; i < 100; i++) raw[i + 1] = i;
	smartArrayWrapper<int,smartHost> A(&raw[1], 4, 5, 5, scopeGlobal);
#define AT(n, x, y, z) (A.pos() == n && A.ix == x && A.iy == y && A.iz == z && A.iw == 0)

	CHECK(A.seek4(1, 1, 1) == 25 && AT(25, 1, 1, 1));
	CHECK(A.nextX() == 26 && AT(26, 2, 1, 1));
	CHECK(A.nextY(2) == 34 && AT(34, 2, 3, 1));
	CHECK(A.nextZ() == 54 && AT(54, 2, 3, 2));
	CHECK(A.prevZ() == 34 && A.prevY() == 30 && A.prevX() == 29 && AT(29, 1, 2, 1));
	CHECK(A.adv4(1, 1, 1) == 54 && AT(54, 2, 3, 2));
	CHECK(A.adv(2) == 56 && AT(56, 0, 4, 2)); // into the next row
	CHECK(A.seek(99) == 99 && AT(99, 3, 4, 4));
	CHECK(A-- == 98 && AT(98, 2, 4, 4) && ++A == 99);
	CHECK(*A.seek4_ref(2, 0, 0, 0) == 2 && *A.adv4_ref(1, 1, 0, 0) == 7 && AT(7, 3, 1, 0));

	A.setViewDim(10, 10);
	CHECK(A.vseek4(2, 3, 0, 0) == 32 && A.vix == 2 && A.viy == 3);
	CHECK(A.vadv4(1, 2) == 53 && A.vpos() == 53 && A.vix == 3 && A.viy == 5);
	CHECK(A.vadv(-4) == 49 && A.vix == 9 && A.viy == 4);
	CHECK(A.vseek(10) == 10 && A.vix == 0 && A.viy == 1);

	printf("14 move messages expected:\n");
	A.seek(99); A.vseek(99);
	CHECK(A++ == 99 && ++A == 99 && A.adv() == 99 && A.nextX() == 99 && A.nextZ() == 99 && AT(99, 3, 4, 4)); // stays
	CHECK(A.adv4_ref(1, 0, 0, 0) == NULL && A.seek(100) == 99 && A.pos() == 99);
	CHECK(A.vadv() == 99 && A.vadv4(0, 1) == 99 && A.vpos() == 99);
	A.seek(0); A.vseek(0);
	CHECK(A-- == 0 && --A == 0 && A.prevY() == 0 && A.seek(-1) == 0 && AT(0, 0, 0, 0));
	CHECK(A.vseek(-1) == 0 && A.vpos() == 0);
#undef AT

	std::vector<int> v(20);
	for (int i = 0; i < 20; i++) v[i] = i;
	smartArrayWrapper<int,smartDevice> D(toDevice(v), 4, 5, scopeLocal);
	int* out = smartArray<int,smartDevice>(4);
	moveInKernel<<<1, 1>>>(D, out);
	CHECK(cudaDeviceSynchronize() == cudaSuccess);
	std::vector<int> r = fromDevice(out, 4);
	CHECK(r[0] == 8 && r[1] == 0 && r[2] == 2 && r[3] == 4);
	smartFree(out, smartDevice);
}

__global__ void sliceInKernel(smartArrayWrapper<int,smartDevice> w)
{
	smartArrayWrapper<int,smartDevice> row = w.sliceY(2, 1);
	if (threadIdx.x < row.getlenX()) row(threadIdx.x) = -1;
}

static void testSlice()
{
	std::vector<int> a(120);
	for (int i = 0; i < 120; i++) a[i] = i;
	smartArrayWrapper<int,smartHost> A2(&a[0], 10, 12, scopeGlobal), A3(&a[0], 4, 5, 6, scopeGlobal), A4(&a[0], 2, 3, 4, 5, scopeGlobal);

	smartArrayWrapper<int,smartHost> part = A2.slice(20, 10);
	CHECK(part.getlen() == 10 && part(0) == 20 && part(9) == 29);
	smartArrayWrapper<int,smartHost> rows = A2.sliceY(2, 3);
	CHECK(rows.getlenX() == 10 && rows.getlenY() == 3 && rows(4, 1) == A2(4, 3));
	smartArrayWrapper<int,smartHost> planes = A3.sliceZ(1, 2);
	CHECK(planes.getlenZ() == 2 && planes(3, 2, 1) == A3(3, 2, 2));
	smartArrayWrapper<int,smartHost> volumes = A4.sliceW(3, 2);
	CHECK(volumes.getlenW() == 2 && volumes(1, 2, 3, 1) == A4(1, 2, 3, 4));
	CHECK(A2.slice(110, 10).getlen() == 10 && A2.slice(5, 0).getlen() == 0);
	part(0) = 500;
	CHECK(a[20] == 500);
	a[20] = 20;

	printf("6 slice messages expected:\n");
	CHECK(A2.slice(111, 10).inner_ptr() == NULL);
	CHECK(A2.slice(-1, 5).getlen() == 0);
	CHECK(A2.slice(5, -1).getlen() == 0);
	CHECK(A2.slice(2147483647, 2147483647).getlen() == 0);
	CHECK(A2.sliceY(10, 3).getlen() == 0);
	CHECK(A3.sliceY(0, 1).getlen() == 0);

	// on the device, and slices must never free the data
	{
		smartArrayWrapper<short,smartDevice> D(smartArray<short,smartDevice>(100), 100, scopeLocal);
		smartArrayWrapper<short,smartDevice> s = D.slice(10, 5);
		CHECK(s.destroy() == cudaSuccess && s.inner_ptr() == NULL);
		__clean_globals = ON;
		{ smartArrayWrapper<short,smartDevice> t = D.slice(10, 5); smartArrayWrapper<short,smartDevice> u = t.slice(1, 2); }
		__clean_globals = OFF;
		CHECK(cudaGetLastError() == cudaSuccess);
		CHECK(fromDevice(D.inner_ptr(), 100)[99] == 0);
	}
	smartArrayWrapper<int,smartDevice> D(toDevice(a), 10, 12, scopeLocal);
	sliceInKernel<<<1, 32>>>(D);
	CHECK(cudaDeviceSynchronize() == cudaSuccess);
	std::vector<int> r = fromDevice(D.inner_ptr(), 120);
	CHECK(r[19] == 19 && r[20] == -1 && r[29] == -1 && r[30] == 30);

	std::vector<int> src(10, 7);
	smartArrayWrapper<int,smartHost> S(&src[0], 10, scopeGlobal);
	CHECK((D.sliceY(4, 1) = S) == cudaSuccess); // write through a slice
	r = fromDevice(D.inner_ptr(), 120);
	CHECK(r[39] == 39 && r[40] == 7 && r[49] == 7 && r[50] == 50);
}

// copies every kind of box out of a 4 x 5 x 3 x 2 array and compares it with plain loops
template <int from, int to> static void checkCopySlice()
{
	const int n = 120;
	std::vector<int> a(n), got(n + 1);
	for (int i = 0; i < n; i++) a[i] = i;
	smartArrayWrapper<int,smartHost> H(&a[0], n, scopeGlobal), G(&got[0], n + 1, scopeGlobal);
	smartArrayWrapper<int,from> A(smartArray<int,from>(n), 4, 5, 3, 2, scopeLocal);
	smartArrayWrapper<int,to> B(smartArray<int,to>(n + 1), n + 1, scopeLocal);
	CHECK((A = H) == cudaSuccess);

	int boxes[][8] = {{0,4,0,5,0,3,0,2}, {1,2,1,3,1,2,0,2}, {3,1,0,5,2,1,1,1}, {0,4,2,2,0,1,0,1}, {2,1,4,1,2,1,1,1}};
	for (int b = 0; b < 5; b++)
	{
		int *x = boxes[b], count = x[1] * x[3] * x[5] * x[7], at = 0;
		got.assign(n + 1, -5);
		CHECK((B = G) == cudaSuccess);
		CHECK(A.copySlice(B, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]) == cudaSuccess);
		CHECK((G = B) == cudaSuccess);
		bool same = true;
		for (int w = 0; w < x[7]; w++) for (int k = 0; k < x[5]; k++) for (int j = 0; j < x[3]; j++) for (int i = 0; i < x[1]; i++)
			same = same && got[at++] == (x[0] + i) + 4 * ((x[2] + j) + 5 * ((x[4] + k) + 3 * (x[6] + w)));
		CHECK(same);
		CHECK(got[count] == -5); // nothing written after the box
	}
}

static void testCopySlice()
{
	checkCopySlice<smartHost,smartHost>();
	checkCopySlice<smartHost,smartDevice>();
	checkCopySlice<smartDevice,smartHost>();
	checkCopySlice<smartDevice,smartDevice>();
	checkCopySlice<smartPinnedHost,smartDevice>();
	checkCopySlice<smartDevice,smartPinnedHost>();

	std::vector<int> a(100, 1), b(5, 0);
	smartArrayWrapper<int,smartHost> A(&a[0], 10, 10, scopeGlobal), B(&b[0], 5, scopeGlobal);
	CHECK(A.copySlice(B, 3, 5) == cudaSuccess && b[4] == 1); // only the first dimension
	b.assign(5, 0);
	printf("2 copySlice messages expected:\n");
	CHECK(A.copySlice(B, 0, 3, 0, 2) != cudaSuccess); // 6 elements into 5
	CHECK(A.copySlice(B, 8, 3) != cudaSuccess);
	CHECK(b == std::vector<int>(5, 0));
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

template <typename State> static void checkRandomRanges(State* states)
{
	const int n = 1 << 18;
	int* d = smartArray<int,smartDevice>(n);
	CHECK(smartRandr(d, -3, 3, n, states) == cudaSuccess);
	std::vector<int> x = fromDevice(d, n);
	int count[6] = {0}; bool inRange = true;
	for (int i = 0; i < n; i++) { if (x[i] >= -3 && x[i] < 3) count[x[i] + 3]++; else inRange = false; }
	CHECK(inRange);
	for (int v = 0; v < 6; v++) CHECK(count[v] > n / 6 * 0.95 && count[v] < n / 6 * 1.05); // each equally likely

	CHECK(smartRandr(d, -2000000000, 2000000000, 512, 512, states) == cudaSuccess); // wider than an int
	x = fromDevice(d, n);
	double mean = 0; int odd = 0; inRange = true;
	for (int i = 0; i < n; i++) { mean += (double)x[i] / n; odd += x[i] & 1; inRange = inRange && x[i] >= -2000000000 && x[i] < 2000000000; }
	CHECK(inRange && mean > -2e7 && mean < 2e7);
	CHECK(odd > n * 0.49 && odd < n * 0.51);
	CHECK(smartRandr(d, 5, 5, n, states) == cudaSuccess && fromDevice(d, n)[0] == 5);
	smartFree(d, smartDevice);
}

// initDefaultRand is called once, and the sequence continues for the whole program
static void testRandomSession()
{
	const int n = 1000;
	float* d = smartArray<float,smartDevice>(n);
	std::vector<float> expected[3];
	CHECK(initDefaultRand(4096, 77) == cudaSuccess);
	for (int i = 0; i < 3; i++) { CHECK(smartRandu(d, n) == cudaSuccess); expected[i] = fromDevice(d, n); }
	CHECK(releaseDefaultRand() == cudaSuccess);

	CHECK(initDefaultRand(4096, 77) == cudaSuccess); // same seed, same sequence
	curandState* states = defaultStates;
	CHECK(smartRandu(d, n) == cudaSuccess);
	CHECK(fromDevice(d, n) == expected[0]);
	CHECK(initDefaultRand(8192, 5) == cudaSuccess && defaultStates == states); // must not restart it
	CHECK(smartRandu(d, n) == cudaSuccess);
	CHECK(fromDevice(d, n) == expected[1]);
	CHECK(randomFromSecondFile(d, n) == cudaSuccess); // another file continues it
	CHECK(fromDevice(d, n) == expected[2]);

	curandState* second = NULL;
	CHECK(initAgainInSecondFile(&second) > 0 && second == states);
	CHECK(releaseDefaultRand() == cudaSuccess);
	printf("1 random state message expected:\n");
	CHECK(randomFromSecondFile(d, n) != cudaSuccess); // released for every file
	smartFree(d, smartDevice);
}

static void testRandom()
{
	float* unused = smartArray<float,smartDevice>(16);
	printf("2 random state messages expected:\n");
	CHECK(smartRandu(unused, 16) != cudaSuccess); // not initialized yet: must not reach the GPU
	CHECK(smartRandr(unused, 0.0f, 1.0f, 4, 4, defaultMRG32kstate) != cudaSuccess);
	CHECK(cudaDeviceSynchronize() == cudaSuccess);
	smartFree(unused, smartDevice);

	CHECK(initDefaultRand(100, 1234) == cudaSuccess); // fewer states than threads
	CHECK(initDefaultRand_MRG32k(4096, 1234) == cudaSuccess);
	curandState* xorwow = defaultStates;
	curandStateMRG32k3a* mrg = defaultMRG32kstate;
	checkRandom(xorwow);
	checkRandom(mrg);
	checkRandomRanges(xorwow);
	checkRandomRanges(mrg);

	double* dd = smartArray<double,smartDevice>(1000);
	CHECK(smartRandu(dd, 10, 10, 10) == cudaSuccess);
	std::vector<double> x = fromDevice(dd, 1000);
	int onlyFloat = 0;
	for (int i = 0; i < 1000; i++) onlyFloat += (double)(float)x[i] == x[i];
	CHECK(onlyFloat < 10);
	smartFree(dd, smartDevice);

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

static void testOverloads()
{
	int* p = smartArray<int,smartHost>(100);
	size_t n = 100; short s = 10;
	typedef smartArrayWrapper<int,smartHost> W;
	W a(p, 10, 10), b(p, 100, scopeGlobal), c(p, n, true), d(p, 5, s, scopeGlobal), e(p, 5, 4, 5), f(p, 5, 4, 5, true), g(p, 1, 2, 5, 10), h((const int*)p, 10, 10);
	CHECK(a.getlenY() == 10 && b.getlen() == 100 && b.getlenY() == 1 && c.getlen() == 100);
	CHECK(d.getlen() == 50 && e.getlenZ() == 5 && f.getlenZ() == 5 && f.getlenW() == 1 && g.getlenW() == 10 && h.getlenY() == 10);
	a.wrap(p, 20, 5);
	CHECK(a.getlenY() == 5);
	a.wrap(p, 100, true);
	CHECK(a.getlenY() == 1);
	b.wrap(p, 10, 10);
	b(3, 2) = 7;
	CHECK(p[23] == 7 && b(23, false) == 7 && b(3, 2, true) == 7 && b(3u, (size_t)2) == 7);
	smartFree(p, smartHost);
	CHECK(sizeof(b.getlen()) == 8 && sizeof(b.pos()) == 8);
}

struct addOne { __device__ char operator()(char x) { return x + 1; } };

// More than 2^31 elements. Uses 2 GB of pinned host memory, which the GPU can access, so no GPU memory is needed.
static void testLarge()
{
	const smartSize n = 65536LL * 32769, last = n - 1;
	cudaError_t status;
	char* p = smartArray<char,smartPinnedHost>(65536, 32769, status); // the product overflows an int
	CHECK(status == cudaSuccess);
	if (status != cudaSuccess) return;
	smartArrayWrapper<char,smartPinnedHost> A(p, 65536, 32769, scopeLocal);
	CHECK(A.getlen() == n);

	A(65535, 32768) = 5;
	CHECK(p[last] == 5 && A[last] == 5);
	A.seek(last);
	CHECK(A.pos() == last && A.peek4(0, 0) == 5 && A.peek(-1) == 0);
	CHECK(A.slice(last, 1)(0) == 5 && A.sliceY(32768, 1)(65535) == 5);
	char box[4] = {0};
	smartArrayWrapper<char,smartHost> B(box, 4, scopeGlobal);
	CHECK(A.copySlice(B, 65534, 2, 32767, 2) == cudaSuccess && box[3] == 5);

	char *d = smartArray<char,smartDevice>(1024), *r = smartArray<char,smartDevice>(1);
	smartReduce_kl(r, d, p, n, 1024, 256, smartMax<char>());
	CHECK(fromDevice(r, 1)[0] == 5);
	smartBlockReduceSUM(p, r, n);
	CHECK(fromDevice(r, 1)[0] == 5);
	transfrom_core<<<1024, 256>>>(p, n, addOne());
	CHECK(cudaDeviceSynchronize() == cudaSuccess && p[0] == 1 && p[last] == 6);
	CHECK(smartFillAsync(p, n, (char)9) == cudaSuccess);
	CHECK(cudaDeviceSynchronize() == cudaSuccess && p[0] == 9 && p[last] == 9);
	CHECK(initDefaultRand() == cudaSuccess);
	CHECK(smartRandr(p, (char)1, (char)4, n) == cudaSuccess);
	CHECK(cudaDeviceSynchronize() == cudaSuccess && p[last] >= 1 && p[last] <= 4);
	releaseDefaultRand();
	releaseSmartReduceParams(d);
	smartFree(d, smartDevice); smartFree(r, smartDevice);
}

int main(int argc, char** argv)
{
	testDeviceAndTiming();
	testAllocation();
	testOverloads();
	testCopy();
	testOwnership();
	testBorrowed();
	testNavigation();
	testPeek();
	testMoves();
	testSlice();
	testCopySlice();
	testReductions();
	testRandom();
	testRandomSession();
	if (argc > 1 && strcmp(argv[1], "large") == 0) testLarge();
	printf(failures ? "%d check(s) FAILED\n" : "All tests passed\n", failures);
	return failures ? 1 : 0;
}
