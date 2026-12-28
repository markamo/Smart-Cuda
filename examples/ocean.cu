// An ocean made of 250 000 waves. An FFT adds them up for every frame. See tutorials/9_ocean.md
//
//     oceanExample                 live. drag to look around, scroll to go up and down, up and down keys change the wind,
//                                  1 shows the ocean, 2 the heights, 3 the waves before the FFT. space pauses
//     oceanExample pictures        saves the result of every stage to a folder, without a window
//     oceanExample check           compares it with the theory of waves
//     oceanExample benchmark       the FFT of this file, and cuFFT if there is a GPU
#include "smartCuda_lib/smartCuda_window.h"
#include "smartCuda_lib/smartCuda_algorithms.h"
#include <string>
#ifdef OCEAN_CUFFT // set by CMake. another CUDA library, used on the same memory
#include <cufft.h>
#endif

const float pi = 3.14159265f, gravity = 9.81f;
const float patch = 400; // meters. the ocean repeats after this distance

// ---- stage 1: the waves. how high is each one, and which way does it go?

// the wave number of an element, in radians for each meter. the second half of the array holds the negative ones
smartAnywhere float waveNumber(smartSize i, smartSize n) { return 2 * pi / patch * (i < n / 2 ? i : i - n); }

// a random number from 0 to 1 that depends only on its position, so all threads can make theirs at the same time
smartAnywhere float random(unsigned int x, unsigned int y, unsigned int seed)
{
	unsigned int v = x * 374761393u + y * 668265263u + seed * 2246822519u;
	v = (v ^ (v >> 15)) * 2246822519u; v = (v ^ (v >> 13)) * 3266489917u; v ^= v >> 16;
	return ((v >> 8) + 0.5f) / 16777216.0f;
}

// how much energy do waves of this length and direction have, after the wind blew for a long time? Pierson and Moskowitz, 1964
smartAnywhere float energyOf(float kx, float kz, float wind)
{
	const float k = sqrtf(kx * kx + kz * kz);
	if (k == 0 || kx <= 0) return 0; // the wind blows along x. no wave goes against it
	const float w = sqrtf(gravity * k), peak = 0.877f * gravity / wind, r = peak / w;
	const float energy = 0.0081f * gravity * gravity / powf(w, 5) * expf(-1.25f * r * r * r * r); // for each frequency
	const float direction = 2 / pi * (kx / k) * (kx / k);
	return energy * direction * (0.5f * gravity / w) / k; // for each kx and kz
}

smartCompute makeWaves(smartView<float2, smartWrite> start, float wind, unsigned int seed)
{
	smartSize i = smartX(), j = smartY(), n = start.sizeX();
	if (i >= n || j >= n) return;
	start(i, j) = make_float2(0, 0);
	if (i == n / 2 || j == n / 2) return; // the shortest wave has no partner in the other direction
	const float cell = 2 * pi / patch, size = sqrtf(energyOf(waveNumber(i, n), waveNumber(j, n), wind) * cell * cell / 2);
	const unsigned int x = (unsigned int)i, y = (unsigned int)j;
	const float far = sqrtf(-logf(random(x, y, seed))), angle = 2 * pi * random(x, y, seed + 1000003u);
	start(i, j) = make_float2(size * far * cosf(angle), size * far * sinf(angle));
}

// ---- stage 2: time. long waves are faster than short ones
smartAnywhere float2 times(float2 a, float2 b) { return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

// heights: the waves now. sideways: how far the water moves along x (first number) and z (second number)
smartCompute moveWaves(smartView<float2> start, smartView<float2, smartWrite> heights, smartView<float2, smartWrite> sideways, float time)
{
	smartSize i = smartX(), j = smartY(), n = start.sizeX();
	if (i >= n || j >= n) return;
	const float kx = waveNumber(i, n), kz = waveNumber(j, n), k = sqrtf(kx * kx + kz * kz), angle = sqrtf(gravity * k) * time;
	const float2 a = start(i, j), b = start((n - i) % n, (n - j) % n), turn = make_float2(cosf(angle), -sinf(angle));
	const float2 there = times(a, turn), back = times(make_float2(b.x, -b.y), make_float2(turn.x, -turn.y));
	const float2 h = make_float2(there.x + back.x, there.y + back.y);
	heights(i, j) = h;
	// two real results fit in one FFT: x in the first number, z in the second one
	const float x = k > 0 ? kx / k : 0, z = k > 0 ? kz / k : 0;
	const float2 side = make_float2(-h.y, h.x); // i * h: a quarter of a wave later
	sideways(i, j) = make_float2(x * side.x - z * side.y, x * side.y + z * side.x);
}

// ---- stage 3: the FFT, which adds all waves in every place

// one of log2(n) passes along x or z: combines pairs of results, so that each one contains twice as many waves
smartCompute fftPass(smartView<float2> in, smartView<float2, smartWrite> out, smartSize done, bool alongX)
{
	const smartSize half = in.sizeX() / 2, j = smartX(), line = smartY();
	if (j >= half || line >= in.sizeX()) return;
	const smartSize inside = j % done, to = (j - inside) * 2 + inside;
	const float angle = pi * inside / done;
	const float2 a = alongX ? in(j, line) : in(line, j), b = times(alongX ? in(j + half, line) : in(line, j + half), make_float2(cosf(angle), sinf(angle)));
	const float2 sum = make_float2(a.x + b.x, a.y + b.y), difference = make_float2(a.x - b.x, a.y - b.y);
	if (alongX) { out(to, line) = sum; out(to + done, line) = difference; }
	else { out(line, to) = sum; out(line, to + done) = difference; }
}

struct Fft // of n x n waves. n must be a power of 2
{
	smartMemory<float2> other;
	bool own; // use the kernel above, also if there is cuFFT
#ifdef OCEAN_CUFFT
	cufftHandle plan;
	explicit Fft(int n, bool own = false) : other(smartOwn<float2>(n, n)), own(own)
	{
		if (cufftPlan2d(&plan, n, n, CUFFT_C2C) != CUFFT_SUCCESS) throw smartError("cuFFT could not make a plan");
	}
	~Fft() { cufftDestroy(plan); }
#else
	explicit Fft(int n, bool = true) : other(smartOwn<float2>(n, n)), own(true) {}
#endif
	Fft(const Fft &) = delete;

	void run(smartMemory<float2> &waves)
	{
#ifdef OCEAN_CUFFT
		if (!own)
		{
			if (cufftExecC2C(plan, waves.data(), waves.data(), CUFFT_INVERSE) != CUFFT_SUCCESS) throw smartError("cuFFT failed");
			return;
		}
#endif
		const smartSize n = waves.sizeX();
		for (int direction = 0; direction < 2; direction++)
			for (smartSize done = 1; done < n; done *= 2)
			{
				smartLaunch(fftPass, {n / 2, n}, waves, other, done, direction == 0);
				swap(waves, other);
			}
	}
};

// ---- stage 4: the surface. water also moves sideways, which makes the crests sharp

// between the elements, and the ocean repeats at its edges
smartAnywhere float heightAt(const smartView<float> &a, float x, float z)
{
	const smartSize n = a.sizeX();
	const float u = x / patch * n, v = z / patch * n, fu = floorf(u), fv = floorf(v), p = u - fu, q = v - fv;
	const smartSize i = (((smartSize)fu % n) + n) % n, j = (((smartSize)fv % n) + n) % n, i1 = (i + 1) % n, j1 = (j + 1) % n;
	return (1 - q) * ((1 - p) * a(i, j) + p * a(i1, j)) + q * ((1 - p) * a(i, j1) + p * a(i1, j1));
}
smartAnywhere float2 moveAt(const smartView<float2> &a, float u, float v) // u and v count elements
{
	const smartSize n = a.sizeX();
	const float fu = floorf(u), fv = floorf(v), p = u - fu, q = v - fv;
	const smartSize i = (((smartSize)fu % n) + n) % n, j = (((smartSize)fv % n) + n) % n, i1 = (i + 1) % n, j1 = (j + 1) % n;
	const float2 A = a(i, j), B = a(i1, j), C = a(i, j1), D = a(i1, j1);
	return make_float2((1 - q) * ((1 - p) * A.x + p * B.x) + q * ((1 - p) * C.x + p * D.x), (1 - q) * ((1 - p) * A.y + p * B.y) + q * ((1 - p) * C.y + p * D.y));
}

// which water arrives at this place? asks a few times, each time a little closer
smartCompute makeSurface(smartView<float2> heights, smartView<float2> sideways, smartView<float, smartWrite> surface, smartView<float, smartWrite> foam)
{
	smartSize i = smartX(), j = smartY(), n = surface.sizeX();
	if (i >= n || j >= n) return;
	const float cells = n / patch;
	float u = (float)i, v = (float)j;
	for (int k = 0; k < 5; k++) { const float2 d = moveAt(sideways, u, v); u = i - d.x * cells; v = j - d.y * cells; }
	surface(i, j) = moveAt(heights, u, v).x;
	// foam: where the water is pushed together. 1: not at all, 0: the surface folds over
	const float2 left = moveAt(sideways, u - 1, v), right = moveAt(sideways, u + 1, v), front = moveAt(sideways, u, v - 1), back = moveAt(sideways, u, v + 1);
	const float xx = 1 + (right.x - left.x) * cells / 2, zz = 1 + (back.y - front.y) * cells / 2, xz = (back.x - front.x) * cells / 2, zx = (right.y - left.y) * cells / 2;
	foam(i, j) = xx * zz - xz * zx;
}

// ---- stage 5: the picture

smartAnywhere float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
smartAnywhere float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
smartAnywhere float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
smartAnywhere float3 unit(float3 a) { return a * (1 / sqrtf(dot(a, a))); }
smartAnywhere float between(float v, float low, float high) { return v < low ? low : v > high ? high : v; }
smartAnywhere float3 mix(float3 a, float3 b, float t) { t = between(t, 0, 1); return a * (1 - t) + b * t; }

struct Eye
{
	float3 position, right, up, forward;
	Eye(float yaw, float pitch, float high)
	{
		position = make_float3(0, high, 0);
		forward = make_float3(cosf(yaw) * cosf(pitch), sinf(pitch), sinf(yaw) * cosf(pitch));
		right = make_float3(-sinf(yaw), 0, cosf(yaw));
		up = make_float3(-cosf(yaw) * sinf(pitch), cosf(pitch), -sinf(yaw) * sinf(pitch));
	}
	smartAnywhere float3 ray(smartSize i, smartSize j, smartSize w, smartSize h) const
	{
		return unit(forward + right * ((i + 0.5f - w * 0.5f) / h) + up * ((h * 0.5f - j - 0.5f) / h));
	}
};

smartAnywhere float3 skyColor(float3 along, float3 sun)
{
	const float high = between(along.y, 0, 1), near = fmaxf(dot(along, sun), 0);
	return mix(make_float3(0.80f, 0.70f, 0.60f), make_float3(0.12f, 0.27f, 0.52f), sqrtf(high) * 1.3f) + make_float3(1.0f, 0.55f, 0.25f) * (0.5f * powf(near, 12));
}

smartCompute drawOcean(smartView<float> surface, smartView<float> foam, smartView<uchar4, smartWrite> picture, Eye eye, float3 sun, float highest)
{
	smartSize i = smartX(), j = smartY(), w = picture.sizeX(), h = picture.sizeY();
	if (i >= w || j >= h) return;
	const float3 along = eye.ray(i, j, w, h);
	float3 color = skyColor(along, sun) + make_float3(1, 0.9f, 0.7f) * (dot(along, sun) > 0.9999f ? 4.0f : 0.0f);
	const float farthest = 3000;

	// walk along the ray until it is under the water. far above it, the steps are long
	float t = eye.position.y > highest ? along.y < 0 ? (highest - eye.position.y) / along.y : farthest : 0, last = t;
	bool hit = false;
	for (int k = 0; k < 400 && t < farthest; k++)
	{
		const float3 p = eye.position + along * t;
		if (p.y > highest && along.y >= 0) break;
		const float above = p.y - heightAt(surface, p.x, p.z);
		if (above < 0) { hit = true; break; }
		last = t; t += fmaxf(0.5f * above, 0.05f + 0.002f * t);
	}
	if (hit)
	{
		for (int k = 0; k < 8; k++) // go back to the exact place
		{
			const float middle = 0.5f * (last + t);
			const float3 p = eye.position + along * middle;
			if (p.y > heightAt(surface, p.x, p.z)) last = middle; else t = middle;
		}
		const float3 p = eye.position + along * t;
		const float d = fmaxf(patch / surface.sizeX(), 0.003f * t); // far away, a pixel sees many small waves: use their average
		const float3 normal = unit(make_float3(heightAt(surface, p.x - d, p.z) - heightAt(surface, p.x + d, p.z), 2 * d, heightAt(surface, p.x, p.z - d) - heightAt(surface, p.x, p.z + d)));
		const float facing = between(-dot(along, normal), 0, 1);
		float3 mirror = along + normal * (2 * facing);
		mirror.y = fabsf(mirror.y);
		// water is a mirror if you look along it, and a window if you look down (Fresnel, in the short form of Schlick)
		const float reflected = 0.02f + 0.98f * powf(1 - facing, 5);
		const float3 inside = make_float3(0.005f, 0.045f, 0.065f) + make_float3(0.02f, 0.14f, 0.12f) * between(0.35f + p.y / highest * 0.5f, 0, 1);
		color = inside * (1 - reflected) + skyColor(mirror, sun) * reflected;
		color = color + make_float3(1.0f, 0.75f, 0.45f) * (1.5f * powf(fmaxf(dot(mirror, sun), 0), 250));
		const float white = between((0.62f - heightAt(foam, p.x, p.z)) * 3, 0, 1) * between(1.5f - t / 400, 0, 1);
		color = mix(color, make_float3(0.75f, 0.78f, 0.8f), white);
		const float3 flat = unit(make_float3(along.x, 0.02f, along.z));
		color = mix(color, skyColor(flat, sun), 1 - expf(-t / 1200)); // mist
	}
	// very bright light becomes white slowly, and the square root is for the screen
	picture(i, j) = make_uchar4((unsigned char)(255 * sqrtf(1 - expf(-1.6f * color.x))), (unsigned char)(255 * sqrtf(1 - expf(-1.6f * color.y))), (unsigned char)(255 * sqrtf(1 - expf(-1.6f * color.z))), 255);
}

struct Ocean
{
	smartMemory<float2> start, heights, sideways;
	smartMemory<float> surface, foam;
	Fft fft;
	float wind = 0;

	explicit Ocean(int n, bool ownFft = false) : start(smartOwn<float2>(n, n)), heights(smartOwn<float2>(n, n)), sideways(smartOwn<float2>(n, n)),
		surface(smartOwn<float>(n, n)), foam(smartOwn<float>(n, n)), fft(n, ownFft) {}

	void blow(float speed, unsigned int seed = 1) // meters for each second
	{
		wind = speed;
		smartLaunch(makeWaves, start.shape(), start, wind, seed);
	}
	void move(float time)
	{
		smartLaunch(moveWaves, start.shape(), start, heights, sideways, time);
		fft.run(heights);
		fft.run(sideways);
		smartLaunch(makeSurface, surface.shape(), heights, sideways, surface, foam);
	}
	float usualHeight() const { return 0.21f * wind * wind / gravity; } // from the bottom to the top of the higher waves
	void draw(smartMemory<uchar4> &picture, const Eye &eye) const
	{
		smartLaunch(drawOcean, picture.shape(), surface, foam, picture, eye, unit(make_float3(0.95f, 0.16f, 0.25f)), 1.5f * usualHeight() + 0.1f);
	}
};

// ---- is it right?
smartCompute square(smartView<float2> in, smartView<double, smartWrite> out)
{
	smartSize i = smartX();
	if (i < in.size()) out[i] = (double)in[i].x * in[i].x;
}

static int check()
{
	bool good = true;
	const int n = 256;
	auto report = [&](const char *what, double value, double wanted, double allowed) {
		const bool ok = fabs(value - wanted) <= allowed;
		good = good && ok;
		printf("%-6s %s: %.4g, should be %.4g, at most %.2g away\n", ok ? "ok" : "WRONG", what, value, wanted, allowed);
	};

	// 1. a single wave must be a cosine, and move with the speed sqrt(g / k)
	{
		Ocean one(n);
		std::vector<float2> waves(n * n, make_float2(0, 0));
		const int a = 5, b = 3;
		waves[a + n * b] = make_float2(0.5f, 0); // 1 m high
		one.start = waves;
		const float time = 7.3f;
		smartLaunch(moveWaves, one.start.shape(), one.start, one.heights, one.sideways, time);
		one.fft.run(one.heights);
		const std::vector<float2> h = one.heights.toVector();
		const double kx = 2 * M_PI / patch * a, kz = 2 * M_PI / patch * b, w = sqrt(gravity * sqrt(kx * kx + kz * kz));
		double worst = 0;
		for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) worst = std::max(worst, fabs(h[i + n * j].x - cos(kx * i * patch / n + kz * j * patch / n - w * time)));
		report("one wave of 1 m after 7.3 s, largest error in m", worst, 0, 1e-4);
		// with the sideways movement its crest gets narrow and its valley wide. the skewness tells how much: 3 / sqrt(8) * steepness
		one.fft.run(one.sideways);
		smartLaunch(makeSurface, one.surface.shape(), one.heights, one.sideways, one.surface, one.foam);
		const double middle = smartMeasure(one.surface).mean;
		double sum2 = 0, sum3 = 0;
		for (float v : one.surface.toVector()) { sum2 += pow(v - middle, 2); sum3 += pow(v - middle, 3); }
		const double wanted = 3 / sqrt(8.0) * sqrt(kx * kx + kz * kz);
		report("how much sharper its crest is than its valley", sum3 / (n * n) / pow(sum2 / (n * n), 1.5), wanted, 0.05 * wanted);
	}
	// 2. both FFTs must give the same
	Ocean sea(n), sea2(n, true);
	sea.blow(8); sea2.blow(8);
	sea.move(3); sea2.move(3);
	if (!sea.fft.own)
	{
		const std::vector<float2> a = sea.heights.toVector(), b = sea2.heights.toVector();
		double worst = 0;
		for (size_t i = 0; i < a.size(); i++) worst = std::max(worst, (double)fabsf(a[i].x - b[i].x));
		report("cuFFT and the FFT of this file, largest difference in m", worst, 0, 1e-5);
	}
	// 3. a real sea has no imaginary part
	{
		double worst = 0;
		for (float2 h : sea.heights.toVector()) worst = std::max(worst, (double)fabsf(h.y));
		report("imaginary part of the heights in m", worst, 0, 1e-5);
	}
	// 4. the height of the sea. each sea is random, so take the average of many
	for (float wind : {6.0f, 8.0f, 10.0f})
	{
		auto squares = smartOwn<double>((smartSize)n * n);
		double sum = 0;
#ifdef SMART_CUDA
		const int seas = 64;
		const double allowed = 0.03;
#else
		const int seas = 16; // slower, so fewer, and a less exact average
		const double allowed = 0.06;
#endif
		for (int s = 0; s < seas; s++)
		{
			sea.blow(wind, 1 + s);
			sea.move(0);
			smartLaunch(square, squares.size(), sea.heights, squares);
			sum += smartSum(squares) / squares.size();
		}
		char what[100];
		snprintf(what, sizeof(what), "wave height in m with %g m/s of wind", wind);
		report(what, 4 * sqrt(sum / seas), 0.21 * wind * wind / gravity, allowed * 0.21 * wind * wind / gravity);
	}
	return good ? 0 : 1;
}

static int benchmark()
{
	const int n = 512;
	auto waves = smartOwn<float2>(n, n), a = smartOwn<float2>(n, n), b = smartOwn<float2>(n, n);
	smartLaunch(makeWaves, waves.shape(), waves, 8.0f, 1u);
	Fft own(n, true), best(n);
	smartBenchmark bench("adding 512 x 512 waves");
	bench.add("the FFT of this file", [&] { a = waves; own.run(a); });
	if (!best.own) bench.add("cuFFT", [&] { b = waves; best.run(b); });
	bench.run();
	bench.print();
	return 0;
}

int main(int argc, char **argv)
try
{
	const std::string mode = argc > 1 ? argv[1] : "";
	if (mode == "check") return check();
	if (mode == "benchmark") return benchmark();
#ifdef SMART_CUDA
	const int n = 512, w = 1280, h = 720;
#else
	const int n = 256, w = 640, h = 360;
#endif
	Ocean ocean(n);
	ocean.blow(9);
	auto picture = smartOwn<uchar4>(w, h);
	// the waves before the FFT, with the longest in the middle
	auto spectrum = smartOwn<float>(n, n);
	auto showWaves = [&] {
		auto &start = ocean.start;
		smartFor2D(i, j, n, n, start, spectrum) { const float2 a = start((i + n / 2) % n, (j + n / 2) % n); spectrum(i, j) = log10f(sqrtf(a.x * a.x + a.y * a.y) + 1e-6f); };
	};

	if (mode != "")
	{
		ocean.move(20);
		showWaves();
		ocean.draw(picture, Eye(0.25f, -0.10f, 6));
		smartSave(spectrum, (mode + "/ocean_1_waves.png").c_str(), -5, -1);
		smartSave(ocean.surface, (mode + "/ocean_2_surface.png").c_str());
		smartSave(ocean.foam, (mode + "/ocean_3_foam.png").c_str(), 0.3f, 1.3f, smartGray);
		smartSave(picture, (mode + "/ocean_4_picture.png").c_str());
		smartTimer timer;
		const int frames = 20;
		for (int f = 0; f < frames; f++) { ocean.move(20 + f * 0.02f); ocean.draw(picture, Eye(0.25f, -0.10f, 6)); }
		printf("%d x %d waves, %d x %d pixels: %.2f ms for each frame\n", n, n, w, h, timer.milliseconds() / frames);
		return 0;
	}

	smartWindow window(w, h, "Smart CUDA ocean");
	float yaw = 0.25f, pitch = -0.10f, high = 6, time = 0;
	smartSize x, y, lastX = 0, lastY = 0;
	bool held = false, paused = false;
	int stage = 1;
	smartTimer clock;
	while (window.isOpen())
	{
		for (int k = 1; k <= 3; k++) if (window.pressed('0' + k)) stage = k;
		if (window.pressed(GLFW_KEY_SPACE)) paused = !paused;
		const float wind = between(ocean.wind + (window.pressed(GLFW_KEY_UP) ? 1.0f : 0) - (window.pressed(GLFW_KEY_DOWN) ? 1.0f : 0), 3, 12);
		if (wind != ocean.wind) ocean.blow(wind);
		const bool now = window.mouse(x, y);
		if (now && held && stage == 1) { yaw -= (x - lastX) * 0.002f; pitch = between(pitch + (y - lastY) * 0.002f, -1.4f, 0.6f); }
		held = now; lastX = x; lastY = y;
		high = between(high * (float)pow(1.1, window.scroll()), 3, 200);
		const float passed = (float)clock.milliseconds() / 1000;
		clock.restart();
		if (!paused) time += passed; // real seconds, whatever the speed of the computer

		smartTimer timer;
		ocean.move(time);
		if (stage == 1) ocean.draw(picture, Eye(yaw, pitch, high));
		if (stage == 3) showWaves();
		char text[100];
		snprintf(text, sizeof(text), "wind %g m/s, waves of %.1f m\n%.1f ms", ocean.wind, ocean.usualHeight(), timer.milliseconds());
		window.label(text);
		if (stage == 1) window.show(picture);
		if (stage == 2) window.show(ocean.surface, -ocean.usualHeight(), ocean.usualHeight());
		if (stage == 3) window.show(spectrum, -5, -1);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
