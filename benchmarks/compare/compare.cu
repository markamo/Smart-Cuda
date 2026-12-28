// Runs the same problems in plain CUDA, Thrust and Smart CUDA, compares every result with a normal loop on the CPU,
// and measures the time from CPU memory back to CPU memory.
//     compareExample           checks and times. "compareExample check" only checks
#include "smartCuda_lib/smartCuda_algorithms.h"
#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/for_each.h>
#include <thrust/inner_product.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <utility>

namespace add_plain {
#include "add/plain.cu"
}
namespace add_thrust {
#include "add/thrust.cu"
}
namespace add_smart {
#include "add/smart.cu"
}
namespace heat_plain {
#include "heat/plain.cu"
}
namespace heat_thrust {
#include "heat/thrust.cu"
}
namespace heat_smart {
#include "heat/smart.cu"
}
namespace dot_plain {
#include "dot/plain.cu"
}
namespace dot_thrust {
#include "dot/thrust.cu"
}
namespace dot_smart {
#include "dot/smart.cu"
}
namespace sort_plain {
#include "sort/plain.cu"
}
namespace sort_thrust {
#include "sort/thrust.cu"
}
namespace sort_smart {
#include "sort/smart.cu"
}
namespace groups_plain {
#include "groups/plain.cu"
}
namespace groups_thrust {
#include "groups/thrust.cu"
}
namespace groups_smart {
#include "groups/smart.cu"
}
namespace nbody_plain {
#include "nbody/plain.cu"
}
namespace nbody_thrust {
#include "nbody/thrust.cu"
}
namespace nbody_smart {
#include "nbody/smart.cu"
}

static bool good = true, timing = true;

// the largest difference, compared with the largest value
static double difference(const std::vector<double> &a, const std::vector<double> &b)
{
	if (a.size() != b.size()) return INFINITY;
	double worst = 0, largest = 0;
	for (size_t i = 0; i < a.size(); i++)
	{
		if (!(fabs(a[i] - b[i]) <= worst)) worst = fabs(a[i] - b[i]); // also not a number
		largest = std::max(largest, fabs(b[i]));
	}
	return worst / largest;
}
template <typename T> static std::vector<double> numbers(const std::vector<T> &a) { return std::vector<double>(a.begin(), a.end()); }
static std::vector<double> numbers(double a) { return {a}; }
static std::vector<double> numbers(const std::vector<float4> &a)
{
	std::vector<double> r;
	for (float4 v : a) { r.push_back(v.x); r.push_back(v.y); r.push_back(v.z); }
	return r;
}

template <typename Result, typename Plain, typename Thrust, typename Smart>
static void compare(const char *title, const Result &expected, double allowed, Plain plain, Thrust thrust, Smart smart)
{
	const double d[3] = {difference(numbers(plain()), numbers(expected)), difference(numbers(thrust()), numbers(expected)), difference(numbers(smart()), numbers(expected))};
	const bool ok = d[0] <= allowed && d[1] <= allowed && d[2] <= allowed;
	good = good && ok;
	printf("%-6s %-34s", ok ? "ok" : "WRONG", title);
	if (!ok) printf(" differences %g %g %g, allowed %g", d[0], d[1], d[2], allowed);
	if (timing)
	{
		smartBenchmark bench(title, 21);
		bench.add("plain", [&] { plain(); });
		bench.add("thrust", [&] { thrust(); });
		bench.add("smart", [&] { smart(); });
		bench.run();
		for (int i = 0; i < 3; i++) printf(" %8.2f ms (%.2f - %.2f)", bench.milliseconds(i), bench.low(i), bench.high(i));
	}
	printf("\n");
}

int main(int argc, char **argv)
try
{
	timing = !(argc > 1 && std::string(argv[1]) == "check");
	std::mt19937 random(1);
	std::uniform_real_distribution<float> number(0, 1);
	printf("results compared with a loop on the CPU%s\n", timing ? ". times: plain CUDA, Thrust, Smart CUDA, with all copies" : "");

	const int n = 3000000; // not a power of 2
	std::vector<float> x(n), y(n);
	for (float &v : x) v = number(random);
	for (float &v : y) v = number(random);
	{
		std::vector<float> r(n);
		for (int i = 0; i < n; i++) r[i] = 2.5f * x[i] + y[i];
		compare("add: y += a * x", r, 1e-6, [&] { return add_plain::run(2.5f, x, y); }, [&] { return add_thrust::run(2.5f, x, y); }, [&] { return add_smart::run(2.5f, x, y); });
	}
	{
		const int w = 700, h = 500, steps = 1000;
		std::vector<float> plate(x.begin(), x.begin() + w * h), now = plate, next = plate;
		for (int s = 0; s < steps; s++)
		{
			for (int j = 1; j < h - 1; j++) for (int i = 1; i < w - 1; i++) next[i + w * j] = 0.25f * (now[i - 1 + w * j] + now[i + 1 + w * j] + now[i + w * (j - 1)] + now[i + w * (j + 1)]);
			std::swap(now, next);
		}
		compare("heat: 1000 steps", now, 1e-5, [&] { return heat_plain::run(plate, w, h, steps); }, [&] { return heat_thrust::run(plate, w, h, steps); }, [&] { return heat_smart::run(plate, w, h, steps); });
	}
	{
		double r = 0;
		for (int i = 0; i < n; i++) r += (double)x[i] * y[i];
		compare("dot: sum of x * y", r, 1e-12, [&] { return dot_plain::run(x, y); }, [&] { return dot_thrust::run(x, y); }, [&] { return dot_smart::run(x, y); });
	}
	{
		std::vector<float> r;
		for (float v : x) if (v > 0.3f) r.push_back(v);
		std::sort(r.begin(), r.end());
		compare("sort: the values above a level", r, 0, [&] { return sort_plain::run(x, 0.3f); }, [&] { return sort_thrust::run(x, 0.3f); }, [&] { return sort_smart::run(x, 0.3f); });
	}
	{
		const int groups = 1000;
		std::vector<int> group(n);
		for (int i = 0; i < n; i++) group[i] = (int)(random() % groups);
		std::vector<double> r(groups), count(groups);
		for (int i = 0; i < n; i++) { r[group[i]] += x[i]; count[group[i]]++; }
		for (int g = 0; g < groups; g++) r[g] /= count[g];
		compare("groups: the mean of each", r, 1e-5, [&] { return groups_plain::run(group, x, groups); }, [&] { return groups_thrust::run(group, x, groups); }, [&] { return groups_smart::run(group, x, groups); });
	}
	{
		const int bodies = 8000;
		std::vector<float4> b(bodies), r(bodies);
		for (float4 &v : b) v = make_float4(number(random), number(random), number(random), number(random));
		for (int i = 0; i < bodies; i++)
		{
			double ax = 0, ay = 0, az = 0;
			for (const float4 &o : b)
			{
				const double dx = o.x - b[i].x, dy = o.y - b[i].y, dz = o.z - b[i].z, strength = o.w / pow(dx * dx + dy * dy + dz * dz + 0.001, 1.5);
				ax += dx * strength; ay += dy * strength; az += dz * strength;
			}
			r[i] = make_float4((float)ax, (float)ay, (float)az, 0);
		}
		compare("nbody: every body pulls on every other", r, 1e-5, [&] { return nbody_plain::run(b); }, [&] { return nbody_thrust::run(b); }, [&] { return nbody_smart::run(b); });
	}
	return good ? 0 : 1;
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
