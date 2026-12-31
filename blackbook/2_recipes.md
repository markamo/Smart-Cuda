# 2. Recipes

"I want to..." Copy a recipe and change it. In all of them, `v` is a `std::vector` on the CPU, and `a`, `b` and `out` are arrays on the GPU.

## Data

### Move data to the GPU and back
<!-- code
const int n = 1000;
std::vector<float> v(n, 3.0f);
---
CHECK(v[999] == 3);
-->
```C++
smartMemory<float> a;
a = v;             // gets the size of v
v = a.toVector();  // or, into a vector that has the right size: smartBorrow(v) = a;
```

### Load and save files
<!-- code
std::vector<float> numbers(12);
for (int k = 0; k < 12; k++) numbers[k] = k * 0.5f;
{ auto first = smartOwn<float>(4, 3); first = numbers; smartSave(first, "land.npy"); smartSave(first, "land.bin"); }
{ FILE *f = fopen("flow.csv", "w"); fputs("day,flow\n1,2.5\n2,\n3,4\n", f); fclose(f); }
---
CHECK(land.sizeX() == 4 && land.sizeY() == 3 && land.toVector() == numbers);
CHECK(onCpu(1, 0) == 0.5f && raw.sizeY() == 3 && raw.get(3, 2) == 5.5f);
CHECK(flow.size() == 3 && flow.get(0) == 2.5f && std::isnan(flow.get(1)));
-->
```C++
auto land = smartLoad<float>("land.npy");             // to the GPU, with the shape of the file
auto onCpu = smartLoad<float, smartHost>("land.npy"); // to the CPU
auto raw = smartLoad<float>("land.bin", 4, 3);        // only numbers: you say the type and the shape
smartLoad(land, "land.npy");                          // into memory that exists: for many files
smartSave(land, "land.csv");                          // the ending decides

smartTable table("flow.csv");                         // columns with names
auto flow = table.column<float>("flow");              // empty cells are NaN
flow.print("flow");                                   // flow: 3 float, 12 bytes on GPU 0, from 2.5 to 4, mean 3.25, 1 NaN or infinite
```
`.npy` files are those of numpy: `np.save("land.npy", a)` and `np.load("land.npy")`. `a[y, x]` in Python is `a(x, y)` here. They are the best choice for large data: exact, with a shape, and as fast as the disk. Text is for small data and for other programs.

### Fill an array
<!-- code
const int n = 1000;
---
CHECK(a.get(5) == 7 && b.get(5) == 5);
-->
```C++
auto a = smartOwn<float>(n), b = smartOwn<float>(n); // new memory is 0
smartFor(i, n, a) { a[i] = 7; };
smartFor(i, n, b) { b[i] = (float)i; };              // 0, 1, 2...
```

### Work on a part of an array
A slice is borrowed: it uses the same memory, and must not live longer than the array.
<!-- code
auto image = smartOwn<float>(64, 48);
---
CHECK(image.get(0, 9) == 0 && image.get(0, 10) == 1 && image.get(63, 19) == 1 && image.get(0, 20) == 0 && image.get(5, 40) == 1);
-->
```C++
auto rows = image.slice(10, 10);              // 10 rows, starting with row 10
smartFor(i, rows.size(), rows) { rows[i] = 1; };
image.slice(40, 5) = image.slice(12, 5);      // copies 5 rows
```
For columns, or a rectangle, start a loop of that size and add the offset: see [cut out, turn and resize](#cut-out-turn-and-resize-a-picture).

### Let someone look, but not change
`peek` is live and read-only. A function that takes `smartMemory<const T>` cannot change the data: the compiler refuses it.
<!-- code
auto now = smartOwn<float>(64, 48);
---
CHECK(brightest == 0 && first.get(0) == 5 && before.get(0) == 0);
-->
```C++
double highestOf(const smartMemory<const float> &a) // can only read
{
	return smartMeasure(a).high;
}

double brightest = highestOf(now.peek());
auto first = now.peek(0, 1);              // the first row, live
auto before = now.copy(0, 1);             // the first row, as it is now
smartFor(i, now.size(), now) { now[i] = 5; };
```

### Store several values for each element
Any plain `struct` works. Values that are used together should stay together.
<!-- code
const int n = 100;
---
NEAR(points.get(3).x, 0.1, 1e-6);
-->
```C++
struct Point { float x, y, speed; int kind; };

auto points = smartOwn<Point>(n);
const float dt = 0.1f;
smartFor(i, n, points) { points[i].speed = 1; };
smartFor(i, n, points) { points[i].x += points[i].speed * dt; };
```

### Return memory from a function, or keep it in a class
Memory is moved, not copied. The one who holds it frees it.
<!-- code
---
CHECK(simulation.now.get(3) == 1 && ones.owns());
-->
```C++
smartMemory<float> makeOnes(smartSize n)
{
	auto a = smartOwn<float>(n);
	smartFor(i, n, a) { a[i] = 1; };
	return a;
}
struct Simulation
{
	smartMemory<float> now, next;
	explicit Simulation(smartSize n) : now(makeOnes(n)), next(smartOwn<float>(n)) {}
};

auto ones = makeOnes(100);
Simulation simulation(100);
```

### Use memory from other code
<!-- code
auto theirs = smartOwn<float>(1000);
float *pointer = theirs.data();
---
CHECK(theirs.get(999) == 2);
-->
```C++
auto a = smartBorrow(pointer, 1000);       // never frees it
smartFor(i, 1000, a) { a[i] = 2; };
```

### Give memory to Thrust or another library
`a.data()` is a normal pointer. Everything that runs on the GPU works in the usual order.
<!-- code: gpu
auto a = smartOwn<int>(1000);
smartFor(i, 1000, a) { a[i] = (int)i; };
---
CHECK(odd == 500);
-->
```C++
struct Odd { __device__ int operator()(int v) const { return v % 2; } };

int odd = thrust::transform_reduce(thrust::device, a.data(), a.data() + a.size(), Odd{}, 0, thrust::plus<int>());
```

### Compute an FFT with cuFFT
<!-- code: cufft
const int w = 32, h = 16;
auto waves = smartOwn<float2>(w, h);
smartFor(i, w * h, waves) { waves[i] = make_float2((float)(i % 7), 0); };
const float first = waves.get(3).x;
---
NEAR(waves.get(3).x, first, 1e-4);
-->
```C++
cufftHandle plan;
cufftPlan2d(&plan, h, w, CUFFT_C2C);                                  // the slow direction comes first
cufftExecC2C(plan, waves.data(), waves.data(), CUFFT_FORWARD);
cufftExecC2C(plan, waves.data(), waves.data(), CUFFT_INVERSE);
smartFor(i, waves.size(), waves) { waves[i].x /= w * h; waves[i].y /= w * h; }; // cuFFT does not divide
cufftDestroy(plan);
```
Link with `-lcufft`. A complete program is the [ocean](../examples/ocean.cu).

### Work with more data than fits on the GPU
<!-- code
std::vector<float> huge(1050, 1.0f);
const smartSize part = 100;
---
CHECK(huge[0] == 3 && huge[1049] == 3);
-->
```C++
auto all = smartBorrow(huge);                               // the vector, without copying
auto a = smartOwn<float>(part);
for (smartSize start = 0; start < all.size(); start += part)
{
	const smartSize count = std::min(part, all.size() - start);
	auto here = a.slice(0, count);
	here = all.slice(start, count);
	smartFor(i, count, here) { here[i] = here[i] * 2 + 1; };
	all.slice(start, count) = here;
}
```

### Copy faster
`smartPinnedHost` is CPU memory that the GPU can read directly. Making it is slow, so make it once and use it many times.
<!-- code
const int n = 1000;
auto a = smartOwn<float>(n);
---
CHECK(a.get(10) == 10);
-->
```C++
auto staging = smartOwn<float, smartPinnedHost>(n);
for (int i = 0; i < n; i++) staging(i) = (float)i; // used like normal memory
a = staging;
```

### Use one array on the CPU and the GPU
<!-- code
---
CHECK(result == 6);
-->
```C++
auto a = smartOwn<float, smartUnified>(100);
a(5) = 3;                                     // the CPU
smartFor(i, a.size(), a) { a[i] *= 2; };      // the GPU
float result = a(5);                          // after smartLaunch, call smartWait() first
```
Good for a first version. If both use the whole array again and again, `=` is faster.

## Calculating

### Calculate something for each element
<!-- code
const int n = 1000;
std::vector<float> x(n, 4.0f), y(n);
---
CHECK(y[0] == 2 && y[999] == 2);
-->
```C++
smartFor(i, n, x, y) { y[i] = sqrtf(x[i]); };
```
With vectors, this copies the data both ways. For several loops, keep it in `smartOwn` memory.

### Use the neighbours of an element
Here, a blur. Positions outside the picture use the nearest one inside.
<!-- code
const int w = 50, h = 40;
auto image = smartOwn<float>(w, h);
smartFor(i, w * h, image) { image[i] = 3; };
auto out = smartOwn<float>(w, h);
---
NEAR(out.get(0, 0), 3, 1e-5);
NEAR(out.get(49, 39), 3, 1e-5);
-->
```C++
smartCompute blur(smartView<float> in, smartView<float, smartWrite> out, int radius)
{
	const smartSize i = smartX(), j = smartY(), w = in.sizeX(), h = in.sizeY();
	if (i >= w || j >= h) return;
	float sum = 0;
	for (int y = -radius; y <= radius; y++)
		for (int x = -radius; x <= radius; x++)
		{
			const smartSize p = i + x, q = j + y;
			sum += in(p < 0 ? 0 : p >= w ? w - 1 : p, q < 0 ? 0 : q >= h ? h - 1 : q);
		}
	out(i, j) = sum / ((2 * radius + 1) * (2 * radius + 1));
}

smartLaunch(blur, image.shape(), image, out, 2);
```

### Use a table of weights
A small array is passed like any other. This finds edges.
<!-- code
const int w = 50, h = 40;
auto image = smartOwn<float>(w, h), out = smartOwn<float>(w, h);
smartFor2D(i, j, w, h, image) { image(i, j) = (float)(3 * i); };
---
NEAR(out.get(10, 10), 24, 1e-4);
-->
```C++
auto weights = smartOwn<float>(3, 3);
weights = {-1, 0, 1,
           -2, 0, 2,
           -1, 0, 1};
smartFor2D(i, j, w, h, image, weights, out)
{
	if (i < 1 || j < 1 || i >= w - 1 || j >= h - 1) return; // skips the edge
	float sum = 0;
	for (int y = 0; y < 3; y++)
		for (int x = 0; x < 3; x++) sum += weights(x, y) * image(i + x - 1, j + y - 1);
	out(i, j) = sum;
};
```

### Add up, average, find the largest
<!-- code
const int n = 1000;
auto a = smartOwn<float>(n), b = smartOwn<float>(n);
smartFor(i, n, a, b) { a[i] = (float)(i % 10); b[i] = 2; };
---
CHECK(sum == 4500 && mean == 4.5 && highest == 9 && product == 9000);
-->
```C++
double sum = smartSum(a), mean = sum / a.size();
float highest = smartHighest(a);

auto each = smartOwn<double>(n);                  // the sum of a * b
smartFor(i, n, a, b, each) { each[i] = (double)a[i] * b[i]; };
double product = smartSum(each);
```

### Find where the largest element is
<!-- code: gpu
auto a = smartOwn<float>(1000);
smartFor(i, 1000, a) { a[i] = -(float)((i - 700) * (i - 700)); };
---
CHECK(where == 700);
-->
```C++
const float *first = a.data();
smartSize where = thrust::max_element(thrust::device, first, first + a.size()) - first;
```

### Add up each row
Every thread takes one row.
<!-- code
const int w = 30, h = 20;
auto a = smartOwn<float>(w, h);
smartFor2D(i, j, w, h, a) { a(i, j) = (float)j; };
---
CHECK(rows.get(7) == 210);
-->
```C++
auto rows = smartOwn<double>(h);
smartFor(j, h, a, rows)
{
	double sum = 0;
	for (smartSize i = 0; i < a.sizeX(); i++) sum += a(i, j);
	rows[j] = sum;
};
```
This needs many rows to be fast, as each row is one thread.

### Count how often each value occurs
<!-- code
const int n = 10000, bins = 16;
auto a = smartOwn<float>(n);
smartFor(i, n, a) { a[i] = (i % 100) / 100.0f; };
---
CHECK(smartSum(counts) == n && counts.get(0) == 700);
-->
```C++
smartCompute count(smartView<float> a, smartView<int, smartWrite> counts, float low, float high)
{
	const smartSize i = smartX();
	if (i >= a.size()) return;
	const int bin = (int)((a[i] - low) / (high - low) * counts.size());
	if (bin >= 0 && bin < counts.size()) atomicAdd(&counts[bin], 1);
}

auto counts = smartOwn<int>(bins); // starts with 0
smartLaunch(count, a.size(), a, counts, 0.0f, 1.0f);
```
`atomicAdd` lets many threads add to the same place. The same idea gives the [mean of each group](../benchmarks/compare/README.md#mean-of-each-group). For many elements and few counters, [counters for each block](#count-faster-with-counters-for-each-block) are faster.

### Keep some of the elements
<!-- code
auto a = smartOwn<float>(1000);
smartFor(i, 1000, a) { a[i] = (float)(i % 100); };
---
CHECK(big.size() == 100 && where.size() == 100 && where.get(0) == 90 && where.get(10) == 190);
-->
```C++
struct Above
{
	float level;
	smartAnywhere bool operator()(float v) const { return v >= level; }
};
struct AboveAt // looks at another array, and so finds positions
{
	smartView<float> a;
	float level;
	smartAnywhere bool operator()(int i) const { return a[i] >= level; }
};

auto big = smartFilter(a, Above{90});             // the values

auto position = smartOwn<int>(a.size());
smartFor(i, a.size(), position) { position[i] = (int)i; };
auto where = smartFilter(position, AboveAt{a, 90}); // where they are
```

### Sort, also one array by another
<!-- code: gpu
const int n = 1000;
auto a = smartOwn<float>(n), score = smartOwn<float>(n);
smartFor(i, n, a, score) { a[i] = score[i] = (float)((i * 7) % n); };
---
CHECK(a.get(5) == 5 && best.get(0) == 0 && best.get(7) == 1);
-->
```C++
smartSort(a);                                    // the values themselves

auto best = smartOwn<int>(n);                    // the order: which element comes first?
smartFor(i, n, best) { best[i] = (int)i; };
thrust::sort_by_key(thrust::device, score.data(), score.data() + n, best.data());
```

### Compute a running total
<!-- code
auto a = smartOwn<int>(100);
smartFor(i, 100, a) { a[i] = 1; };
---
CHECK(total.get(0) == 1 && total.get(99) == 100);
-->
```C++
auto total = smartOwn<int>(a.size());
smartScan(a, total);       // a[0], a[0] + a[1], ...
```

### Multiply matrices
Here, `a(column, row)`. This is short, but not the fastest: for large matrices, give the pointers to cuBLAS.
<!-- code
const int n = 20;
auto a = smartOwn<float>(n, n), b = smartOwn<float>(n, n), c = smartOwn<float>(n, n);
smartFor2D(i, j, n, n, a, b) { a(i, j) = (float)(i + 2 * j); b(i, j) = i == j ? 2.0f : 0.0f; };
---
CHECK(c.get(3, 4) == 22);
-->
```C++
smartFor2D(i, j, n, n, a, b, c)
{
	float sum = 0;
	for (smartSize k = 0; k < a.sizeX(); k++) sum += a(k, j) * b(i, k);
	c(i, j) = sum;
};
```

### Find the nearest point
Every point is compared with all others. Up to some 100 000 points, this is often fast enough.
<!-- code
const int n = 500;
auto points = smartOwn<float3>(n);
smartFor(i, n, points) { points[i] = make_float3((float)(i / 2 * 10 + i % 2), 0, 0); };
---
CHECK(nearest.get(10) == 11 && nearest.get(11) == 10);
-->
```C++
auto nearest = smartOwn<int>(n);
smartFor(i, n, points, nearest)
{
	const float3 me = points[i];
	float shortest = INFINITY;
	for (int k = 0; k < points.size(); k++)
	{
		const float dx = points[k].x - me.x, dy = points[k].y - me.y, dz = points[k].z - me.z;
		const float d = dx * dx + dy * dy + dz * dz;
		if (k != i && d < shortest) { shortest = d; nearest[i] = k; }
	}
};
```
For more, sort the points into the cells of a grid, as in the [particles](../examples/particles.cu).

### Use random numbers
A normal generator makes one number after the other. Here, every element makes its own from its position, so the result is the same on every computer. This one estimates pi.
<!-- code
---
NEAR(pi, 3.14159, 0.01);
-->
```C++
smartAnywhere float randomAt(unsigned int i, unsigned int seed) // from 0 to 1
{
	unsigned int v = i * 374761393u + seed * 668265263u;
	v = (v ^ (v >> 15)) * 2246822519u;
	v = (v ^ (v >> 13)) * 3266489917u;
	v ^= v >> 16;
	return ((v >> 8) + 0.5f) / 16777216.0f;
}

const int n = 1000000;
auto inside = smartOwn<int>(n);
smartFor(i, n, inside)
{
	const float x = randomAt((unsigned int)i, 1), y = randomAt((unsigned int)i, 2);
	inside[i] = x * x + y * y < 1;
};
double pi = 4.0 * smartSum(inside) / n;
```
It is good for pictures and simple simulations, not for secrets. For research, use cuRAND.

### Cut out, turn and resize a picture
<!-- code
const int w = 40, h = 30;
auto image = smartOwn<float>(w, h);
smartFor2D(i, j, w, h, image) { image(i, j) = (float)(i + 100 * j); };
---
CHECK(part.get(0, 0) == 507 && turned.get(4, 9) == 409);
NEAR(small.get(1, 1), 252.5, 1e-3);
-->
```C++
const int x0 = 7, y0 = 5;
auto part = smartOwn<float>(16, 12);                    // cut out
smartFor2D(i, j, 16, 12, image, part) { part(i, j) = image(x0 + i, y0 + j); };

auto turned = smartOwn<float>(h, w);                    // rows become columns
smartFor2D(i, j, h, w, image, turned) { turned(i, j) = image(j, i); };

auto small = smartOwn<float>(w / 2, h / 2);             // half the size
smartFor2D(i, j, w / 2, h / 2, image, small)
{
	small(i, j) = (image(2 * i, 2 * j) + image(2 * i + 1, 2 * j) + image(2 * i, 2 * j + 1) + image(2 * i + 1, 2 * j + 1)) / 4;
};
```

## Simulating

### Compute many steps
<!-- code
const int w = 40, h = 30;
auto now = smartOwn<float>(w, h);
smartFor2D(i, j, w, h, now) { now(i, j) = i == 20 && j == 15 ? 100.0f : 0.0f; };
---
NEAR(smartSum(now), 100, 0.01);
-->
```C++
auto next = smartOwn<float>(w, h);
next = now;                                    // the edge, which the loop leaves alone
for (int step = 0; step < 20; step++)
{
	smartFor2D(i, j, w, h, now, next)
	{
		if (i < 1 || j < 1 || i >= w - 1 || j >= h - 1) return;
		next(i, j) = now(i, j) + 0.2f * (now(i - 1, j) + now(i + 1, j) + now(i, j - 1) + now(i, j + 1) - 4 * now(i, j));
	};
	swap(now, next);
}
```

### Simulate in 3D
Heat in a block. Each place looks at its six neighbours.
<!-- code
const int n = 20;
auto now = smartOwn<float>(n, n, n);
smartFor3D(i, j, k, n, n, n, now) { now(i, j, k) = i == 10 && j == 10 && k == 10 ? 1000.0f : 0.0f; };
---
NEAR(smartSum(now), 1000, 0.1);
CHECK(now.get(10, 10, 12) > 0 && now.get(10, 10, 12) == now.get(12, 10, 10));
-->
```C++
auto next = smartOwn<float>(n, n, n);
next = now;
for (int step = 0; step < 8; step++)
{
	smartFor3D(i, j, k, n, n, n, now, next)
	{
		if (i < 1 || j < 1 || k < 1 || i >= n - 1 || j >= n - 1 || k >= n - 1) return;
		const float around = now(i - 1, j, k) + now(i + 1, j, k) + now(i, j - 1, k) + now(i, j + 1, k) + now(i, j, k - 1) + now(i, j, k + 1);
		next(i, j, k) = now(i, j, k) + 0.1f * (around - 6 * now(i, j, k));
	};
	swap(now, next);
}
```
To see it: `window.showVolume(now)`, or one plane with `auto plane = now.slice(10, 1); window.show(plane);`.

### Stop when nothing changes any more
Reading a result back takes time, so do not check after every step.
<!-- code
const int n = 20;
auto now = smartOwn<float>(n), next = smartOwn<float>(n), change = smartOwn<float>(n);
smartFor(i, n, now, next) { now[i] = next[i] = i == n - 1 ? 1.0f : 0.0f; };
---
CHECK(steps < 100000);
NEAR(now.get(10), 10 / 19.0, 1e-3);
-->
```C++
int steps = 0;
for (; steps < 100000; steps++)
{
	smartFor(i, n, now, next, change)
	{
		if (i < 1 || i >= n - 1) return;
		next[i] = (now[i - 1] + now[i + 1]) / 2;
		change[i] = fabsf(next[i] - now[i]);
	};
	swap(now, next);
	if (steps % 50 == 49 && smartHighest(change) < 1e-6f) break;
}
```

### Try thousands of parameters at the same time
One thread for each run of the model. Good for calibration and sensitivity: the model must only fit in one function. Here, it is `dx/dt = -k x`, with the classic Runge-Kutta method.
<!-- code
---
NEAR(final.get(500), exp(-500 * 0.002 * 2), 1e-5);
-->
```C++
smartAnywhere float slope(float x, float k) { return -k * x; } // your model
smartAnywhere float simulate(float k, float dt, int steps)
{
	float x = 1;
	for (int s = 0; s < steps; s++)
	{
		const float a = slope(x, k), b = slope(x + dt / 2 * a, k), c = slope(x + dt / 2 * b, k), d = slope(x + dt * c, k);
		x += dt / 6 * (a + 2 * b + 2 * c + d);
	}
	return x;
}

const int runs = 1000;
auto final = smartOwn<float>(runs);
smartFor(i, runs, final) { final[i] = simulate(i * 0.002f, 0.01f, 200); };
```

### Try all combinations of four parameters
Each direction of a 4D array is one parameter. This finds the best of 160 000 combinations.
<!-- code
---
CHECK(where == 4 + 20 * (7 + 20 * (15 + 20 * 11)));
CHECK(best == 0);
-->
```C++
const int n = 20;
auto error = smartOwn<float>(n, n, n, n);
smartFor4D(a, b, c, d, n, n, n, n, error)
{
	const float p = a / 10.0f, q = b / 10.0f, r = c / 10.0f, s = d / 10.0f;    // the parameters
	error(a, b, c, d) = fabsf(p - 0.4f) + fabsf(q - 0.7f) + fabsf(r - 1.5f) + fabsf(s - 1.1f); // your model
};
float best = smartLowest(error);

smartSize where = 0;                          // position in memory order
std::vector<float> all = error.toVector();
while (all[where] != best) where++;
printf("best at %lld %lld %lld %lld\n", where % n, where / n % n, where / n / n % n, where / n / n / n);
```
Every direction multiplies the work. With more than four parameters, use random combinations: see [thousands of parameters](#try-thousands-of-parameters-at-the-same-time).

### Work on volumes over time
The fourth direction is the time. `slice` gives one moment, as a volume.
<!-- code
const int n = 12, times = 5;
auto film = smartOwn<float>(n, n, n, times);
smartFor4D(i, j, k, t, n, n, n, times, film) { film(i, j, k, t) = (float)(t * t); };
---
CHECK(change.get(3, 3, 3, 0) == 0 && change.get(3, 3, 3, 4) == 7 && moment.sizeZ() == n && moment.get(0) == 9);
-->
```C++
auto change = smartOwn<float>(n, n, n, times);
smartFor4D(i, j, k, t, n, n, n, times, film, change)
{
	change(i, j, k, t) = t > 0 ? film(i, j, k, t) - film(i, j, k, t - 1) : 0;
};
auto moment = film.slice(3, 1);                 // borrowed. a normal 3D array
smartSave(smartDrawVolume(moment, 320, 240), "moment.png");
```

### Run a loop in which steps need earlier steps
Test it first: `smartOrderCheck` throws if the order matters. Then choose what fits.
<!-- code
const int n = 1000, w = 30, h = 20;
auto a = smartOwn<int>(n), b = smartOwn<int>(w, h);
---
CHECK(a.get(999) == 249 && b.get(29, 19) == 48);
-->
```C++
// needs results from 4 steps before: 4 at the same time
smartForOn(smartGroups(4), i, n, a) { if (i >= 4) a[i] = a[i - 4] + 1; };

// needs its left and upper neighbours: one diagonal after the other
smartForOn2D(smartWave(), i, j, w, h, b)
{
	const int left = i > 0 ? b(i - 1, j) : -1, above = j > 0 ? b(i, j - 1) : -1;
	b(i, j) = (left > above ? left : above) + 1;
};
```
Each group and each diagonal is a kernel of its own, so they must be large to be worth it.

## Working in blocks
Threads of a block can share memory, and wait for each other. [Lesson 13](../tutorials/13_blocks.md) explains it from the beginning.

### Let the threads of a block work together
Each block of 256 threads adds up its part, in memory that only this block shares.
<!-- code
auto a = smartOwn<int>(2560);
smartFor(i, 2560, a) { a[i] = 1; };
---
CHECK(sums.get(0) == 256 && sums.get(9) == 256);
-->
```C++
smartCompute blockSum(smartView<int> a, smartView<int, smartWrite> sums)
{
	smartShared int part[256];
	smartTogether { part[smartXlocal()] = smartX() < a.size() ? a[smartX()] : 0; };
	for (int half = 128; half > 0; half /= 2)
		smartTogether                                 // starts when all threads of the block are done with the part before
		{
			const int t = smartXlocal();              // the position in the block
			if (t < half) part[t] += part[t + half];
		};
	smartTogether { if (smartXlocal() == 0) sums[smartXblock()] = part[0]; };
}

auto sums = smartOwn<int>(10);
smartLaunchBlocks(blockSum, a.size(), 256, a, sums);
```
The parts follow each other as they are written. For a value that a thread needs again in a later part, declare `smartCarry<int> sum;` before the parts. Other variables from outside can only be read in a part, and the compiler checks that.

It pays off when many threads want to change the same elements, or read the same ones many times. `examples/blocks.cu` on a TITAN RTX: a histogram is 7 to 18 times faster, and a blur of 17 x 17 is 1.8 times faster. On a CPU with 24 threads, the histogram is 13 to 70 times faster, and the blur as fast as without blocks. For anything else, `smartLaunch` is simpler.

### Count faster, with counters for each block
Many threads that change the same few counters wait for each other. Here each block has its own counters first, and adds them to the result once.
<!-- code
const int n = 100000;
auto a = smartOwn<int>(n);
smartFor(i, n, a) { a[i] = (int)(i % 256); };
---
CHECK(counts.get(0) == 391 && counts.get(255) == 390);
-->
```C++
const int each = 64;                                  // elements for each thread
smartCompute countInBlocks(smartView<int> a, smartView<int, smartWrite> counts)
{
	smartShared int mine[256];
	smartTogether { mine[smartXlocal()] = 0; };        // shared memory is not zeroed
	smartTogether { for (smartSize i = smartX() * each; i < (smartX() + 1) * each && i < a.size(); i++) atomicAdd(&mine[a[i]], 1); };
	smartTogether { if (mine[smartXlocal()] > 0) atomicAdd(&counts[smartXlocal()], mine[smartXlocal()]); };
}

auto counts = smartOwn<int>(256);
smartLaunchBlocks(countInBlocks, (n + each - 1) / each, 256, a, counts); // threads, not elements
```

### Read many neighbours only once
In a large blur, neighbouring threads read almost the same elements. A block copies its part of the picture and the edge around it to shared memory, and then all of its threads read there.
<!-- code
auto in = smartOwn<float>(100, 70), out = smartOwn<float>(100, 70);
smartFor2D(i, j, 100, 70, in) { in(i, j) = (float)i; };
---
NEAR(out.get(50, 30), 50, 1e-4);
NEAR(out.get(0, 69), 36.0 / 17, 1e-4);
-->
```C++
const int reach = 8, tile = 32, wide = tile + 2 * reach;
smartAnywhere smartSize inside(smartSize i, smartSize n) { return i < 0 ? 0 : i >= n ? n - 1 : i; }
smartCompute blur(smartView<float> in, smartView<float, smartWrite> out)
{
	smartShared float near[wide][wide];
	const smartSize left = smartXblock() * tile - reach, top = smartYblock() * tile - reach; // the same for the whole block
	smartTogether
	{
		for (int k = smartXlocal() + tile * smartYlocal(); k < wide * wide; k += tile * tile) // the threads share the copying
			near[k / wide][k % wide] = in(inside(left + k % wide, in.sizeX()), inside(top + k / wide, in.sizeY()));
	};
	smartTogether
	{
		if (smartX() >= out.sizeX() || smartY() >= out.sizeY()) return;
		float sum = 0;
		for (int y = 0; y <= 2 * reach; y++)
			for (int x = 0; x <= 2 * reach; x++) sum += near[smartYlocal() + y][smartXlocal() + x];
		out(smartX(), smartY()) = sum / ((2 * reach + 1) * (2 * reach + 1));
	};
}

smartLaunchBlocks(blur, in.shape(), {tile, tile}, in, out);
```
1.8 times faster than without blocks on a TITAN RTX. For a few neighbours, it is not worth it.

### Change a CUDA kernel with `__syncthreads()` into parts
This kernel moves the numbers of each block by one place, several times:
<!-- code: gpu -->
```C++
__global__ void turn(int *a, int rounds)
{
	__shared__ int part[64];
	const int t = threadIdx.x;
	int mine = a[blockIdx.x * 64 + t];
	for (int r = 0; r < rounds; r++)
	{
		part[t] = mine;
		__syncthreads();
		mine = part[(t + 1) % 64];
		__syncthreads();
	}
	a[blockIdx.x * 64 + t] = mine;
}
```
The same in parts:
<!-- code
auto a = smartOwn<int>(128);
smartFor(i, 128, a) { a[i] = (int)i; };
---
CHECK(a.get(0) == 3 && a.get(63) == 2 && a.get(64) == 67);
-->
```C++
smartCompute turn(smartView<int, smartWrite> a, int rounds)
{
	smartShared int part[64];
	smartCarry<int> mine;                              // it is used after a barrier
	smartTogether { mine = a[smartX()]; };
	for (int r = 0; r < rounds; r++)                   // the loop stays outside
	{
		smartTogether { part[smartXlocal()] = mine; };
		smartTogether { mine = part[(smartXlocal() + 1) % 64]; };
	}
	smartTogether { a[smartX()] = mine; };
}

smartLaunchBlocks(turn, a.size(), 64, a, 3);           // 128 elements: exactly 2 blocks
```
1. Cut the kernel at every `__syncthreads()`. What is between two of them becomes one `smartTogether { ... };`.
2. A loop or an `if` with a barrier inside stays outside of the parts. It must be the same for all threads of the block.
3. Variables that are changed, and used again after a barrier, become a `smartCarry`.
4. Positions, such as `t`, move into the parts.
5. `return` now only ends a part. If threads left the kernel early, repeat the condition in the parts after it.

No time for that? Replace `__syncthreads()` with `smartBarrier()`, and the rest of the CUDA words with those of the [reference](3_reference.md#smartlaunchkernel-shape-arguments). It is as fast on the GPU. On the CPU it is slow, and only works on Linux. `__shared__`, `threadIdx` and `<<<blocks, threads>>>` also work unchanged, but only on the GPU.

## Devices

### Use two GPUs
Each one gets half. The kernels run at the same time, because starting one does not wait.
<!-- code: gpus2
const int n = 1000;
std::vector<float> v(n, 1.0f);
---
CHECK(v[0] == 2 && v[n - 1] == 2);
-->
```C++
auto all = smartBorrow(v);
std::vector<smartMemory<float>> parts;
for (int g = 0; g < 2; g++)
{
	smartOnDevice gpu(g);
	parts.push_back(smartOwn<float>(n / 2));
	parts[g] = all.slice(g * n / 2, n / 2);
	auto &part = parts[g];
	smartFor(i, n / 2, part) { part[i] += 1; };         // runs where part is
}
for (int g = 0; g < 2; g++) all.slice(g * n / 2, n / 2) = parts[g];
```
If the parts need values from each other, copy the edge between them with `slice` and `=`.

### Read between the elements: turn, zoom, combine grids
A texture blends the elements around a position, and knows what to do outside of the data. This reads a coarse grid at every element of a finer one.
<!-- code
auto coarse = smartOwn<float>(10, 10); auto fine = smartOwn<float>(37, 37);
smartFor2D(i, j, 10, 10, coarse) { coarse(i, j) = (float)i; };
---
CHECK(fine.get(0, 0) == 0 && fine.get(36, 5) == 9 && fabs(fine.get(2, 0) - 0.5f) < 0.01f);
-->
```C++
smartTexture<float> grid(coarse);                       // a copy, made for reading
smartFor2D(i, j, 37, 37, grid, fine) { fine(i, j) = grid(i * 0.25f, j * 0.25f); };
grid = coarse;                                          // when the data has changed
```
* `grid(3, 7)` is the element (3, 7), and `grid(3.5f, 7)` is halfway to the next one. In kernels, the parameter is a `smartTextureView<float>`.
* Outside of the data: `smartTexture<float> grid(coarse, smartEdgeWrap)`. Also `smartEdgeSame` (the default), `smartEdgeMirror` and `smartEdgeZero`.
* The GPU blends in 256 steps between two elements. That is fine for pictures, but not for exact work. The CPU version blends exactly.
* On a TITAN RTX, `examples/map.cu benchmark` reads a turned picture 1.3 times faster than normal code, and rays through a volume 2.9 times faster. If the data changes for every kernel, the copy of a picture costs more than the texture saves.

### Write one program for the GPU and the CPU
Compile the same file with `nvcc` or with `g++ -x c++`. Put what only exists on the GPU into `#ifdef`:
<!-- code
auto a = smartOwn<float>(100);
---
CHECK(a.get(9) == 81);
-->
```C++
smartFor(i, a.size(), a) { a[i] = (float)(i * i); }; // on the GPU, or on all cores
#ifdef SMART_CUDA
printf("on the GPU\n");                              // <<<>>>, Thrust, threadIdx, __shared__
#else
printf("on the CPU\n");
#endif
```

## Seeing

### Save a picture
<!-- code
auto a = smartOwn<float>(64, 48);
smartFor2D(i, j, 64, 48, a) { a(i, j) = (float)i; };
-->
```C++
smartSave(a, "a.png");                     // from the smallest to the largest value
smartSave(a, "b.png", 0, 100, smartGray);  // with your own range, black to white
```

### Watch a simulation live
<!-- code: window
smartCompute spread(smartView<float> now, smartView<float, smartWrite> next) { smartSize i = smartX(); if (i < now.size()) next[i] = now[i]; }
auto now = smartOwn<float>(64, 64), next = smartOwn<float>(64, 64);
-->
```C++
smartWindow window(800, 800, "heat");
bool paused = false;
while (window.isOpen())
{
	if (window.pressed(GLFW_KEY_SPACE)) paused = !paused;
	for (int step = 0; step < 10 && !paused; step++)
	{
		smartLaunch(spread, now.shape(), now, next);
		swap(now, next);
	}
	window.show(now, 0, 1);
}
```

### Change the data with the mouse
<!-- code: window
auto now = smartOwn<float>(64, 64);
smartWindow window(320, 320, "paint", false);
-->
```C++
while (window.isOpen())
{
	smartSize x, y;
	if (window.mouse(x, y))    // while the left button is held: the element under it
		smartFor2D(i, j, now.sizeX(), now.sizeY(), now)
		{
			if ((i - x) * (i - x) + (j - y) * (j - y) < 25) now(i, j) = 1;
		};
	window.show(now, 0, 1);
}
```

### Change a parameter while it runs
<!-- code: window
auto a = smartOwn<float>(64, 64);
smartWindow window(320, 320, "keys", false);
-->
```C++
float speed = 1;
while (window.isOpen())
{
	if (window.pressed(GLFW_KEY_UP)) speed *= 1.1f;
	if (window.pressed(GLFW_KEY_DOWN)) speed /= 1.1f;
	speed *= powf(1.1f, window.scroll());   // or with the mouse wheel
	char text[50];
	snprintf(text, sizeof(text), "speed %.2f", speed);
	window.label(text);
	window.show(a, 0, 1);
}
```

### Compare before and after
<!-- code: window
auto before = smartOwn<float>(64, 64), after = smartOwn<float>(64, 64);
smartFor(i, 64 * 64, before, after) { before[i] = (float)i; after[i] = (float)(i / 2); };
smartWindow window(320, 320, "compare", false);
-->
```C++
while (window.isOpen())
{
	window.compare(before, after);    // drag the divider with the mouse
	// or window.overlay(before, after): the second one in color, on top of the first
}
```

### Show points, balls and volumes
Drag to turn, scroll to zoom.
<!-- code: window
const int n = 100;
auto points = smartOwn<float3>(n);
auto speeds = smartOwn<float>(n);
auto density = smartOwn<float>(16, 16, 16);
smartFor(i, 16 * 16 * 16, density) { density[i] = (float)i; };
smartWindow window(320, 320, "3D", false);
-->
```C++
window.camera.radius = 2;                          // the scene goes from -2 to 2
while (window.isOpen())
{
	window.showBalls(points, speeds, 0.03f);       // the second array gives the colors
	// or window.showPoints(points, speeds, 0.01f);
	// or window.showVolume(density, smartSurface, 0.5f);
}
```
Without a window: `smartSave(smartDrawBalls(points, 800, 600), "balls.png");`

### Put several charts and views on one page
<!-- code
const int n = 200;
auto day = smartOwn<float>(n), measured = smartOwn<float>(n), model = smartOwn<float>(n), low = smartOwn<float>(n), high = smartOwn<float>(n);
smartFor(i, n, day, measured, model, low, high) { day[i] = (float)i; model[i] = 20 + 10 * sinf(i * 0.05f); low[i] = model[i] - 3; high[i] = model[i] + 3; measured[i] = model[i] + 2 * sinf(i * 7.0f); };
auto errors = smartOwn<float>(n);
smartFor(i, n, measured, model, errors) { errors[i] = measured[i] - model[i]; };
---
CHECK(page.size() == 4 && page[0].isShown("measured"));
-->
```C++
smartPage page(2, 2);
page[0].span(2).title("Flow").axes("day", "flow (m3/s)")    // two columns wide
       .band(day, low, high, "uncertain")
       .line(day, model, "model")
       .scatter(day, measured, "measured")
       .level(28, "flood");
page[2].title("How far off?").histogram(errors, 30).axes("error", "days");
page[3].title("Measured and model").scatter(model, measured).equal();
smartSave(page, "flow.png", 1400, 900);
```
In a window, write `window.show(page);` in the loop instead of the last line. The page draws what is in the arrays now, so there is nothing to update. Drag, scroll and press H for the keys.

### Look into a scan or another volume
<!-- code
const int n = 32;
auto scan = smartOwn<float>(n, n, n);
smartFor3D(i, j, k, n, n, n, scan) { const float x = i - 16.0f, y = j - 16.0f, z = k - 16.0f, r = sqrtf(x * x + y * y + z * z); scan(i, j, k) = r < 14 ? (r < 11 ? 0.4f : 1) : 0; };
---
CHECK(page.chosenX() == 10 && page.chosenZ() == 16);
-->
```C++
smartPage page(2, 2);
page.explore(scan, 0.3f);           // three slices, and the surface at 0.3 with a corner cut out
page.choose(10, 20, 16);            // where the slices meet. in a window: click on a slice
smartSave(page, "scan.png", 1200, 900);
```
In a window, page up and page down go through the slices, and V changes how the volume is drawn. `slice(scan, smartAlongX)` and `volume(scan, smartGlow)` are the parts, to make your own page.

### Show land, water, and what is below ground
<!-- code
const int w = 64, h = 48;
auto land = smartOwn<float>(w, h), lake = smartOwn<float>(w, h), table = smartOwn<float>(w, h), clay = smartOwn<float>(w, h), rock = smartOwn<float>(w, h);
smartFor2D(i, j, w, h, land, lake, table, clay, rock) { land(i, j) = 30 + 8 * sinf(i * 0.15f) * cosf(j * 0.15f); lake(i, j) = 26; table(i, j) = 24; clay(i, j) = 15; rock(i, j) = 5; };
---
CHECK(page.size() == 2);
-->
```C++
smartPage page(2, 1);
page[0].title("Land").terrain(land).water(lake);
page[1].title("Below ground").terrain(land).water(lake)
       .groundwater(table)             // the ground is wet below this
       .below(clay).below(rock)        // the tops of deeper layers
       .cut();                         // without one corner
smartSave(page, "land.png", 1400, 700);
```
All of these are heights. Water is only drawn where it is above the ground. `cells(10, 10)` says that an element is 10 by 10 in the unit of the heights, and `tall(3)` makes them three times higher. `paint(values)` colors the surface.

### Show a flow, a mesh, or the surface of a volume
<!-- code
const int w = 80, h = 60, n = 24;
auto u = smartOwn<float>(w, h), v = smartOwn<float>(w, h), speed = smartOwn<float>(w, h);
smartFor2D(i, j, w, h, u, v, speed) { u(i, j) = 0.5f + sinf(i * 0.1f) * cosf(j * 0.1f); v(i, j) = -cosf(i * 0.1f) * sinf(j * 0.1f); speed(i, j) = sqrtf(u(i, j) * u(i, j) + v(i, j) * v(i, j)); };
auto density = smartOwn<float>(n, n, n), x = smartOwn<float>(n, n, n), y = smartOwn<float>(n, n, n), z = smartOwn<float>(n, n, n);
smartFor3D(i, j, k, n, n, n, density, x, y, z) { const float a = i - 11.5f, b = j - 11.5f, c = k - 11.5f; density(i, j, k) = 1 - sqrtf(a * a + b * b + c * c) / 12; x(i, j, k) = -c; y(i, j, k) = 1; z(i, j, k) = a; };
---
CHECK(page[1].isShown("surface") && page[1].isShown("flow") && triangles.size() > 0 && triangles.size() % 3 == 0);
-->
```C++
smartPage page(3, 1);
page[0].title("Wind").image(speed, "speed").streamlines(u, v);        // or arrows(u, v)
page[1].title("Around a cloud").surface(density, 0.4f).streamlines(x, y, z);

auto points = smartOwn<float3>(4);
auto corners = smartOwn<int3>(2);
points = {make_float3(-1, 0, -1), make_float3(1, 0, -1), make_float3(1, 0.5f, 1), make_float3(-1, 0.5f, 1)};
corners = {make_int3(0, 1, 2), make_int3(0, 2, 3)};                   // the numbers of three points
page[2].title("A mesh").mesh(points, corners);
smartSave(page, "flows.png", 1500, 500);

auto triangles = smartTriangles(density, 0.4f);                       // the surface as data: 3 points for each triangle
```
Move the points in a kernel, and the mesh moves. `surface` looks for its triangles again in every picture, so a volume that changes needs nothing else. The third argument of `mesh` and `surface` can be values, for colors.

### Start with an overview, and click for more
<!-- code
const int n = 100;
auto day = smartOwn<float>(n), flow = smartOwn<float>(n), rain = smartOwn<float>(n);
smartFor(i, n, day, flow, rain) { day[i] = (float)i; flow[i] = 10 + 5 * sinf(i * 0.1f); rain[i] = 3 + 2 * cosf(i * 0.1f); };
---
CHECK(page.opens() == "river");
-->
```C++
smartPage page(2, 1);
page.name("overview");
page[0].title("River").line(day, flow).opens("river");      // a click on the title leads to the view "river"
page[1].title("Rain").line(day, rain);

smartPage &river = page.view("river", 1, 2);                // more panels, behind the first ones
river[0].title("Flow").line(day, flow, "flow").axes("day", "m3/s");
river[1].title("Flow and rain").scatter(rain, flow);

page.open("river");                                         // the same from your program
smartSave(page, "river.png", 900, 700);                     // the view that is open
```
In a window, the new picture grows out of the panel, and backspace takes it back. The names of all views are at the top. If a view needs its own work, ask which one is seen: `if (page.opens() == "river") { ... }`.

### Show new data on a page
<!-- code
auto now = smartOwn<float>(32, 32), next = smartOwn<float>(32, 32);
smartFor(i, 32 * 32, next) { next[i] = 1; };
std::vector<float> errors = {3, 2};
---
CHECK(now.get(0) == 1 && next.get(0) == 0);
-->
```C++
smartPage page(2, 1);
page[0].image(now, "heat");
page[1].line(errors, "error");

page.update(now, next);           // instead of swap(now, next): the page shows the new one
errors.push_back(1);
page.update("error", errors);     // other data for the layer with this name
```
If a kernel writes into an array that the page shows, nothing is needed. More in [chapter 8](8_graphics.md#new-data).

### Save a picture of a whole pipeline
<!-- code
auto image = smartOwn<float>(32, 32);
smartPipeline<float> p;
p.add("double", smartOps::scale, p.input(), 2.0f, 0.0f);
-->
```C++
p.run(image);
smartSave(p, "process.png");      // boxes and arrows, with each layer, its shape and its time
```
On a page, next to charts: `page[0].pipeline(p)`.

### Use other keys
<!-- code
smartPage page;
---
CHECK(page.key(smartFlyForward) == 265 && page.key(smartReset) == 0 && page.key(smartHelp) == 'H' && page.key(smartFlyLeft) == 'A');
-->
```C++
page.key(smartFlyForward, GLFW_KEY_UP);  // instead of W
page.key(smartFlyBack, GLFW_KEY_DOWN);   // instead of S
page.key(smartReset, 0);                 // no key
```
All other actions keep their keys, and H shows the ones that are used. If the key had another action, that one has none now. When your program asks for a key itself, with `window.pressed('N')` before `window.show(page)`, the page does not react to it.

### Draw a picture with your own colors
<!-- code
auto height = smartOwn<float>(64, 48);
---
CHECK(picture.get(0, 0).z == 255);
-->
```C++
auto picture = smartOwn<uchar4>(height.sizeX(), height.sizeY());
smartFor2D(i, j, height.sizeX(), height.sizeY(), height, picture)
{
	const float h = height(i, j);
	picture(i, j) = h > 0 ? make_uchar4(60, 160, 60, 255) : make_uchar4(20, 60, 255, 255); // red, green, blue
};
smartSave(picture, "map.png");       // or window.show(picture)
```

### Make a film
<!-- code
auto a = smartOwn<float>(64, 48);
---
CHECK(film.size() == 30 && film.seconds() == 1);
-->
```C++
smartPage page;
page[0].image(a, "waves", smartHeat, -1, 1);
smartFilm film("waves.mp4", 640, 480); // 30 pictures for each second. needs the program ffmpeg
for (int frame = 0; frame < 30; frame++)
{
	smartFor2D(i, j, 64, 48, a) { a(i, j) = sinf(i * 0.2f + frame * 0.1f); };
	film.add(page);
}
film.finish();
```
Slow and fast motion, and recording a live window: [chapter 8](8_graphics.md#films-slow-and-fast-motion).

### Save the data of a simulation, and play it back
<!-- code
auto now = smartOwn<float>(64, 48);
---
CHECK(saved.size() == 10 && record.skipped() == 0 && saved.step(9).get(0) == 9 && saved.step(2).get(5) == 2);
-->
```C++
// #include "smartCuda_lib/smartCuda_record.h", and link with -pthread
smartRecorder record("heat.npy");
for (int step = 0; step < 1000; step++)
{
	smartFor(i, now.size(), now) { now[i] = step / 100; }; // your simulation
	if (step % 100 == 0) record.add(now);                  // returns while the disk still works
}
record.finish();                                               // waits until all is written

smartRecording<float> saved("heat.npy");
smartPage page;
page[0].image(saved.step(0), "heat");
for (long long k = 0; k < saved.size(); k++)
{
	saved.step(k);                                         // reads step k. the page follows
	smartSave(page, "step.png", 400, 300);                 // or window.show(page), or film.add(page)
}
```
In Python: `np.load("heat.npy", mmap_mode="r")[step, y, x]`. More in [chapter 8](8_graphics.md#save-the-data-not-only-the-picture).

## Checking and measuring

### Compare the GPU with a normal loop
Do this for every new kernel. The CPU version can be slow and simple.
<!-- code
const int n = 100000;
std::vector<float> v(n, 0.5f), expected(n), result(n);
---
CHECK(bench.passed());
-->
```C++
smartBenchmark bench("sine", 11);
bench.add("normal loop", [&] { for (int i = 0; i < n; i++) expected[i] = sinf(v[i]); });
bench.add("smartFor", [&] { smartFor(i, n, v, result) { result[i] = sinf(v[i]); }; });
bench.run();
bench.check(smartBorrow(expected), smartBorrow(result), 1e-6);
bench.print();
```

### Find out where a wrong number comes from
<!-- code
auto a = smartOwn<float>(100);
smartFor(i, 100, a) { a[i] = i == 42 ? NAN : 1.0f; };
---
CHECK(s.bad == 1);
-->
```C++
smartStats s = smartMeasure(a);
if (s.bad > 0) printf("%lld elements are not a number\n", s.bad);
smartSave(a.slice(0, 50), "part.png"); // often, a picture shows it at once
```
Check after each step, and look at the first step that has one. Without `-DNDEBUG`, a wrong index in a kernel is reported too.

### Find out if a loop can run in parallel
<!-- code: throws=depend on each other
std::vector<int> a(100);
-->
```C++
smartForOn(smartOrderCheck, i, 100, a) { a[i] = i == 0 ? 1 : a[i - 1] + 1; }; // throws: it cannot
```

### See the time of each part
<!-- code
auto a = smartOwn<float>(1000);
---
CHECK(ms > 0);
-->
```C++
smartTimer timer;
{
	smartLabel label("first part");          // a name in NVIDIA Nsight
	smartFor(i, a.size(), a) { a[i] = 1; };
}
double ms = timer.gpuMilliseconds();         // measured by the GPU
timer.restart();
```

### Find errors
<!-- code
---
CHECK(strstr(message.c_str(), "outside") != NULL);
-->
```C++
std::string message;
try
{
	auto a = smartOwn<float>(100);
	auto b = a.slice(90, 20);     // too long
	smartWait();                  // reports kernels that failed
}
catch (const smartError &e) { message = e.what(); }
```

## Several steps in a row

### Build a pipeline and look inside
<!-- code
auto image = smartOwn<float>(32, 32);
smartFor(i, 32 * 32, image) { image[i] = (float)(32 * 32 - i); };
---
CHECK(result.get(0) == 2 && p.layer("scale").get(0) == 2048 && p.size() == 2);
-->
```C++
smartCompute scale(smartView<float> in, smartView<float, smartWrite> out, float factor)
{
	const smartSize i = smartX(), j = smartY(); // a stage runs for the shape of its input
	if (i < in.sizeX() && j < in.sizeY()) out(i, j) = in(i, j) * factor;
}

smartPipeline<float> p;
p.add("scale", scale, 2.0f);
p.add("sort", [](const smartMemory<float> &in, smartMemory<float> &out) { out = in; smartSort(out); });
auto result = p.run(image);

printf("sorting took %g ms\n", p.milliseconds(2));
p.enable("sort", false);            // what if this step were missing?
p.run(image);
p.enable("sort");
result = p.run(image);
```
With a window: `window.show(p)`. Then the arrow keys change the layer, and D switches a step off.

### Let a pipeline make smaller or larger data
Give the stage the shape of its output. The kernel then runs once for each element of the output. 0 means the same as the layer before.
<!-- code
auto image = smartOwn<float>(64, 48);
smartFor2D(i, j, 64, 48, image) { image(i, j) = (float)i; };
---
CHECK(p.layer("half").sizeX() == 32 && p.layer("half").sizeY() == 24 && result.sizeX() == 1 && result.sizeY() == 24);
NEAR(result.get(0, 7), 31.5, 1e-4);
-->
```C++
smartCompute half(smartView<float> in, smartView<float, smartWrite> out)
{
	const smartSize i = smartX(), j = smartY();
	if (i >= out.sizeX() || j >= out.sizeY()) return;
	out(i, j) = (in(2 * i, 2 * j) + in(2 * i + 1, 2 * j) + in(2 * i, 2 * j + 1) + in(2 * i + 1, 2 * j + 1)) / 4;
}
smartCompute averageOfRow(smartView<float> in, smartView<float, smartWrite> out)
{
	const smartSize j = smartY();
	if (smartX() >= out.sizeX() || j >= out.sizeY()) return;
	float sum = 0;
	for (smartSize i = 0; i < in.sizeX(); i++) sum += in(i, j);
	out(0, j) = sum / in.sizeX();
}

smartPipeline<float> p;
p.add("half", {32, 24}, half);
p.add("averages", {1, 0}, averageOfRow);     // one for each row
auto result = p.run(image);
```
A small neural network made like this is in [lesson 10](../tutorials/10_digits.md).

### Let a pipeline split and join again
`add` returns the layer that it makes. Two stages that read the same layer are two branches. A kernel that reads several layers joins them: first the layers, then the output, then the extra arguments. The output can have another type.
<!-- code
auto image = smartOwn<float>(16, 16);
smartFor(i, 256, image) { image[i] = (float)i; };
---
CHECK(p.layer(marked).get(3) == 1 && p.layer(marked).get(200) == 0 && p.layer<int>("marked").size() == 256);
-->
```C++
smartCompute times(smartView<float> in, smartView<float, smartWrite> out, float factor)
{
	const smartSize i = smartX(), j = smartY();
	if (i < out.sizeX() && j < out.sizeY()) out(i, j) = in(i, j) * factor;
}
smartCompute less(smartView<float> a, smartView<float> b, smartView<int, smartWrite> out, float distance)
{
	const smartSize i = smartX(), j = smartY();
	if (i < out.sizeX() && j < out.sizeY()) out(i, j) = b(i, j) - a(i, j) < distance;
}

smartPipeline<float> p;
auto twice = p.add("twice", times, p.input(), 2.0f);
auto triple = p.add("triple", times, p.input(), 3.0f);
auto marked = p.add("marked", less, twice, triple, 100.0f); // a layer of int
p.run(image);
int first = p.layer(marked).get(0, 0);                      // or p.layer<int>("marked")
```
`run` returns the last layer if it has the type of the pipeline, and empty memory if not.

### Merge layers without writing a kernel
`smartOps` has the usual ones: `sum`, `average`, `largest`, `blend`, `fuse`... Your own function works in the same way.
<!-- code
auto image = smartOwn<float>(64, 48), sensor = smartOwn<float>(16, 12);
smartFor(i, 64 * 48, image) { image[i] = 10; };
smartFor(i, 16 * 12, sensor) { sensor[i] = 20; };
---
CHECK(fabs(p.layer(best).get(5) - 12) < 1e-5 && p.layer(mine).get(5) == 13 && p.layer(all).sizeZ() == 3 && p.layer(parts[2]).get(5) == 13);
-->
```C++
smartAnywhere float mixTwo(float a, float b, float how) { return a * (1 - how) + b * how; }

smartPipeline<float> p;
auto coarse = p.input<float>("coarse");
auto other = p.resize("other", coarse, p.input());            // the same shape as the first input
auto error = p.input<float>("error"), otherError = p.input<float>("other error"); // one number each

auto best = p.add("best", smartOps::fuse, p.input(), error, other, otherError); // the more certain one counts more
auto mine = p.add("mine", smartCall<mixTwo>, p.input(), other, 0.3f);            // your own function

auto all = p.stack("all", p.input(), other, mine);            // three planes
auto parts = p.split("part", all, 3);                         // and back, without a copy

auto one = smartOwn<float>(1), two = smartOwn<float>(1);
one = {1};
two = {2};
p.setInput(coarse, sensor);
p.setInput(error, one);
p.setInput(otherError, two);
p.run(image);
```
Values that are NaN count as missing, and `fuse`, `blend`, `average`, `largest`, `smallest` and `first` leave them out.

### Calculate with matrices
<!-- code
auto matrix = smartOwn<float>(3, 2), vector = smartOwn<float>(3);
matrix = {1, 2, 3, 4, 5, 6};
vector = {1, 0, 2};
---
CHECK(p.layer(product).get(0) == 7 && p.layer(product).get(1) == 16 && fabs(p.layer(length).get(0) - 17.464249f) < 1e-4);
CHECK(fabs(p.layer(unit).get(1) - 0.916157f) < 1e-5 && p.layer(square).sizeX() == 2 && p.layer(square).get(0, 0) == 14 && p.layer(square).get(1, 0) == 32);
-->
```C++
smartPipeline<float> p;
auto a = p.input();                                          // 3 columns, 2 rows
auto v = p.input<float>("v");                                // 3 elements
auto product = p.multiply("product", a, v);                  // 2 elements
auto length = p.add("length", smartOps::sqrt, p.dot("dot", product, product));
auto unit = p.add("unit", smartOps::ratio, product, length); // the same direction, with length 1

auto square = p.multiply("square", a, p.transpose("turned", a)); // 2 x 2
p.setInput(v, vector);
p.run(matrix);
```
For element by element, use `smartOps::product`. For large matrices, [cuBLAS](3_reference.md#matrices) is faster.

### Follow values that change, from noisy measurements (Kalman filter)
Each step has two parts. **Predict**: the last estimate is still the best guess, but less certain, because the value may have changed. **Correct**: `fuse` combines it with the new measurement, and the more certain one counts more. The result is the start of the next step.
<!-- code
const int n = 20000;
std::mt19937 random(1);
std::normal_distribution<float> normal;
std::vector<float> truth(n, 5.0f), seen(n);
auto measure = [&](int step) // the true values change by about 0.1, and the measurements are wrong by about 1. every fifth is missing
{
	for (int i = 0; i < n; i++) { truth[i] += 0.1f * normal(random); seen[i] = (i + step) % 5 == 0 ? NAN : truth[i] + normal(random); }
	return seen;
};
---
const std::vector<float> x = state.toVector(), e = error.toVector();
double wrong = 0, told = 0;
for (int i = 0; i < n; i++) { wrong += (x[i] - truth[i]) * (x[i] - truth[i]) / n; told += e[i] * e[i] / n; }
CHECK(fabs(sqrt(wrong) - 0.327) < 0.015 && fabs(sqrt(told) - 0.327) < 0.005);
-->
```C++
smartAnywhere float lessCertain(float error, float change) { return sqrtf(error * error + change * change); }

auto state = smartOwn<float>(n), error = smartOwn<float>(n);  // n values, each with its own filter
auto measured = smartOwn<float>(n), noise = smartOwn<float>(1);
smartFor(i, n, error) { error[i] = 100; };                    // nothing is known at the start
noise = {1.0f};                                               // the typical error of a measurement

smartPipeline<float> p;                                       // the first input is the last estimate
auto lastError = p.input<float>("last error");
auto z = p.input<float>("measured"), zError = p.input<float>("noise");
auto expected = p.add("expected error", smartCall<lessCertain>, lastError, 0.1f); // the typical change in one step
auto newError = p.add("new error", smartOps::fuseError, p.input(), expected, z, zError);
auto best = p.add("best", smartOps::fuse, p.input(), expected, z, zError);
p.setInput(lastError, error);
p.setInput(z, measured);
p.setInput(zError, noise);

for (int step = 0; step < 100; step++)
{
	measured = measure(step);     // NaN: no measurement here
	p.run(state);
	state = p.layer(best);        // where the next step starts
	error = p.layer(newError);
}
```
Here, one measurement is wrong by 1.0, and the filter by 0.33. `error` says so too, for each value.

* The two numbers matter: how much the values change in one step, and how wrong a measurement is. If the first is too small, the filter reacts too slowly. If it is too large, the result stays noisy.
* If you know how the values change, for example from a model, calculate that first, and use it in place of `p.input()` in both `fuse` stages.
* This is for values that do not depend on each other. Position and speed together need a filter with matrices.

### Stack layers, or join them side by side
`stack` adds a direction, like a pile of sheets. `joinX`, `joinY`, `joinZ` and `joinW` make a direction longer that is already there.
<!-- code
auto image = smartOwn<float>(64, 48);
smartFor(i, 64 * 48, image) { image[i] = 1; };
---
CHECK(p.layer(pile).sizeX() == 64 && p.layer(pile).sizeZ() == 2 && p.layer(wide).sizeX() == 128 && p.layer(wide).sizeY() == 48 && p.layer(tall).sizeY() == 96);
CHECK(p.layer(wide).get(63, 0) == 1 && p.layer(wide).get(64, 0) == 2 && p.layer(tall).get(0, 47) == 1 && p.layer(tall).get(0, 48) == 2);
-->
```C++
smartPipeline<float> p;
auto a = p.input();
auto b = p.add("b", smartOps::scale, a, 2.0f);

auto pile = p.stack("pile", a, b);     // 64 x 48 x 2: on top of each other
auto wide = p.joinX("wide", a, b);     // 128 x 48: side by side
auto tall = p.joinY("tall", a, b);     // 64 x 96: one below the other
p.run(image);
```
Joined layers can have different sizes in the joined direction, for example map tiles.

### Give a pipeline a stack as its input
An input can have up to 4 directions. With `split`, each plane becomes a layer of its own, without a copy. The input is borrowed, so you can change one plane and run again.
<!-- code
std::vector<float> radar(64 * 48, 1.0f), gauges(64 * 48, 2.0f), forecast(64 * 48, 6.0f), newRadar(64 * 48, 4.0f);
---
CHECK(before == 3 && after == 4 && p.layer(from[1]).data() == inputs.data() + 64 * 48);
-->
```C++
auto inputs = smartOwn<float>(64, 48, 3);     // three planes
inputs.slice(0, 1) = radar;                   // from the CPU, or from another array
inputs.slice(1, 1) = gauges;
inputs.slice(2, 1) = forecast;

smartPipeline<float> p;
auto from = p.split("from", p.input(), 3);
p.add("mean", smartOps::average, from[0], from[1], from[2]);
float before = p.run(inputs).get(0, 0);

inputs.slice(0, 1) = newRadar;                // only this plane is copied
float after = p.run().get(0, 0);
```
All planes need the same size and type. If they differ, use `p.input<U>("name")` for each, and `p.resize`.

### Give a pipeline a second input
<!-- code
auto image = smartOwn<float>(16, 16);
auto weights = smartOwn<float>(16, 16);
smartFor(i, 256, image, weights) { image[i] = 2; weights[i] = 5; };
---
CHECK(before == 10 && after == 14);
-->
```C++
smartCompute multiply(smartView<float> a, smartView<float> b, smartView<float, smartWrite> out)
{
	const smartSize i = smartX(), j = smartY();
	if (i < out.sizeX() && j < out.sizeY()) out(i, j) = a(i, j) * b(i, j);
}

smartPipeline<float> p;
auto weight = p.input<float>("weight");       // any type
p.add("weighted", multiply, p.input(), weight);
p.setInput(weight, weights);                       // borrowed, like the input of run()
float before = p.run(image).get(0);

smartFor(i, 256, weights) { weights[i] = 7; };
float after = p.run().get(0);                 // with the same inputs, and their new values
```

### Try other numbers and other kernels, and compare
<!-- code
auto image = smartOwn<float>(64, 64);
smartFor(i, 64 * 64, image) { image[i] = (float)(i % 7); };
---
CHECK(change.count == 64 * 64 && change.largest == 9 && change.different == 2925);
CHECK(p.layer("stronger").get(1) == 2 && factor == 2);
-->
```C++
smartCompute stronger(smartView<float> in, smartView<float, smartWrite> out, float factor)
{
	const smartSize i = smartX(), j = smartY();
	if (i < out.sizeX() && j < out.sizeY()) out(i, j) = in(i, j) * factor;
}
smartCompute steeper(smartView<float> in, smartView<float, smartWrite> out, float factor)
{
	const smartSize i = smartX(), j = smartY();
	if (i < out.sizeX() && j < out.sizeY()) out(i, j) = in(i, j) * in(i, j) - in(i, j) * factor;
}

smartPipeline<float> p;
auto factor = p.knob("factor", 2.0f, 0, 10);         // start, lowest, highest
p.add("stronger", stronger, factor);
p.addVersion("stronger", "steeper", steeper, factor);
p.run(image);

auto before = p.settings();                          // knobs, versions, and what is switched off
factor = 4;
p.chooseVersion("stronger", "steeper");
smartChange change = p.compare(before, "stronger");  // runs both on the same input
printf("%lld different, by %g at most. %g ms, was %g ms\n", (long long)change.different, change.largest, change.millisecondsNow, change.millisecondsBefore);

p.saveSettings("better.txt");
p.useSettings(before);                                       // back again
p.run();
```
`change.difference` has the difference of each element, for `smartSave` or a window. In `window.show(p)` you do all of this with keys: up and down, V and K.

### Run branches on several GPUs, and wait for all
<!-- code
auto image = smartOwn<float>(64, 64);
smartFor(i, 64 * 64, image) { image[i] = 1; };
---
CHECK(p.layer("both").get(0) == p.layer("left").get(0) * 2 && lines == 1);
-->
```C++
smartCompute longWork(smartView<float> in, smartView<float, smartWrite> out, int rounds)
{
	const smartSize i = smartX(), j = smartY();
	if (i >= out.sizeX() || j >= out.sizeY()) return;
	float v = in(i, j);
	for (int k = 0; k < rounds; k++) v = v * 0.5f + 1;
	out(i, j) = v;
}
smartCompute sumOfTwo(smartView<float> a, smartView<float> b, smartView<float, smartWrite> out)
{
	const smartSize i = smartX(), j = smartY();
	if (i < out.sizeX() && j < out.sizeY()) out(i, j) = a(i, j) + b(i, j);
}

int lines = 0;
smartPipeline<float> p;
auto left = p.add("left", longWork, p.input(), 100);
auto right = p.add("right", longWork, p.input(), 100);
p.useDevice("right", smartDeviceCount() - 1); // the last GPU. data is copied when it is needed
p.add("both", sumOfTwo, left, right);         // waits for both by itself
p.sync();                                     // the next stage starts when all before it are done
p.add("report", [&](const smartMemory<float> &in, smartMemory<float> &out) { out = in; lines++; });
p.run(image);                                 // may return before the GPUs are done
p.wait();                                     // now they are
```
* Only worth it if a branch takes much longer than copying its data. Measure it.
* `sync()` is only needed if a function uses something that the pipeline does not know, such as a file, or an array of your own that another stage writes.
* `p.useDevice(1)` moves the whole pipeline.

A complete program with branches is in [lesson 11](../tutorials/11_rivers.md).
