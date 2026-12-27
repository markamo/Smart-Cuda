// Tests for the algorithms: against simple loops, on the GPU and on the CPU
#include "smartCuda_lib/smartCuda_algorithms.h"

static int failures = 0;
#define CHECK(...) do { if (!(__VA_ARGS__)) { failures++; printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); } } while (0)
#define CHECK_ERROR(x) do { bool _thrown = false; try { x; } catch (const smartError &) { _thrown = true; } \
	if (!_thrown) { failures++; printf("FAILED %s:%d: no error from %s\n", __FILE__, __LINE__, #x); } } while (0)

template <typename T> struct Above { T level; smartAnywhere bool operator()(const T &v) const { return v > level; } };
struct Point { float x; int id; };
struct IsEven { smartAnywhere bool operator()(const Point &p) const { return p.id % 2 == 0; } };

static unsigned int random32() { static unsigned int s = 12345; s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

template <typename T, int location> static void check()
{
	for (int n : {1, 2, 1000, 65535, 65536, 1000003})
	{
		std::vector<T> v(n);
		for (T &x : v) x = std::is_floating_point<T>::value ? (T)((int)(random32() % 20001) - 10000) / 8 : (T)random32();
		auto a = smartOwn<T, location>(n);
		a = v;

		// these fractions add up without rounding, so the results must be equal
		decltype(smartSum(a)) sum = 0;
		T low = v[0], high = v[0];
		std::vector<double> running(n);
		double total = 0;
		std::vector<T> big;
		const T level = std::is_floating_point<T>::value ? (T)100 : (T)(std::numeric_limits<T>::max() / 3);
		for (int i = 0; i < n; i++)
		{
			sum += v[i];
			if (v[i] < low) low = v[i];
			if (v[i] > high) high = v[i];
			running[i] = total += (double)v[i];
			if (v[i] > level) big.push_back(v[i]);
		}
		CHECK(smartSum(a) == sum && smartLowest(a) == low && smartHighest(a) == high);
		if (sizeof(T) < 8 || std::is_floating_point<T>::value) // larger integers do not fit in a double
		{
			auto out = smartOwn<double, location>(n);
			smartScan(a, out);
			CHECK(out.toVector() == running);
		}
		CHECK(smartFilter(a, Above<T>{level}).toVector() == big);
		CHECK(a.toVector() == v); // nothing has changed so far
		smartSort(a);
		std::sort(v.begin(), v.end());
		CHECK(a.toVector() == v);
	}
}

template <int location> static void checkSpecial()
{
	auto a = smartOwn<float, location>(6);
	const float inf = INFINITY, minusNan = copysignf(NAN, -1.0f);
	a = {3, minusNan, -inf, NAN, 7, -2};
	CHECK(smartLowest(a) == -inf && smartHighest(a) == 7 && std::isnan(smartSum(a)));
	smartSort(a);
	std::vector<float> v = a.toVector();
	CHECK(v[0] == -inf && v[1] == -2 && v[2] == 3 && v[3] == 7 && std::isnan(v[4]) && std::isnan(v[5]));
	CHECK(std::isnan(smartLowest(a.slice(4, 2))));

	auto bytes = smartOwn<unsigned char, location>(100000);
	bytes = std::vector<unsigned char>(100000, 255);
	CHECK(smartSum(bytes) == 25500000ull); // does not fit in a byte
	auto big = smartOwn<int, location>(4);
	big = {2000000000, 2000000000, 2000000000, -1};
	CHECK(smartSum(big) == 5999999999ll);
	auto wide = smartOwn<long long, location>(4);
	smartScan(big, wide);
	CHECK(wide.get(3) == 5999999999ll);

	auto grid = smartOwn<int, location>(3, 2);
	grid = {5, 1, 4, 2, 6, 3};
	smartSort(grid.slice(1, 1)); // only the second row
	CHECK(grid.toVector() == std::vector<int>({5, 1, 4, 2, 3, 6}));
	smartScan(grid, grid); // in place
	CHECK(grid.toVector() == std::vector<int>({5, 6, 10, 12, 15, 21}));
	const auto &fixed = grid;
	CHECK(smartSum(smartBorrow<location>((const int *)fixed.data(), 6)) == 69);

	auto points = smartOwn<Point, location>(3); // any plain data can be filtered
	points = {{0.5f, 1}, {1.5f, 2}, {2.5f, 4}};
	auto even = smartFilter(points, IsEven());
	CHECK(even.size() == 2 && even.get(0).id == 2 && even.get(1).x == 2.5f);

	auto none = smartOwn<int, location>(0);
	CHECK(smartSum(none) == 0 && smartFilter(none, Above<int>{0}).size() == 0 && smartFilter(big, Above<int>{2000000000}).size() == 0);
	smartSort(none);
	smartScan(none, none);
	CHECK_ERROR(smartLowest(none));
	CHECK_ERROR(smartScan(big, grid)); // different sizes
	CHECK_ERROR(smartScan(grid.slice(0, 1), smartBorrow<location>(grid.data() + 1, 3))); // overlap
}

int main()
{
	try
	{
		check<float, smartDevice>(); check<double, smartDevice>(); check<int, smartDevice>();
		check<unsigned int, smartDevice>(); check<short, smartDevice>(); check<long long, smartDevice>();
		check<float, smartHost>(); check<int, smartHost>(); check<long long, smartHost>(); check<float, smartPinnedHost>(); check<float, smartUnified>(); check<int, smartUnified>();
		checkSpecial<smartDevice>(); checkSpecial<smartHost>(); checkSpecial<smartPinnedHost>(); checkSpecial<smartUnified>();

		if (smartDeviceCount() > 1)
		{
			int before = smartCurrentDevice();
			smartMemory<int> other;
			{ smartOnDevice gpu(before == 0 ? 1 : 0); other = std::vector<int>({3, 1, 2}); }
			smartSort(other);
			auto kept = smartFilter(other, Above<int>{1});
			CHECK(other.get(0) == 1 && smartSum(other) == 6 && kept.device() == other.device() && kept.get(1) == 3 && smartCurrentDevice() == before);
			CHECK_ERROR(smartScan(other, smartOwn<int>(3)));
		}
		smartWait();
	}
	catch (const std::exception &e) { failures++; printf("FAILED, unexpected error: %s\n", e.what()); }
	printf(failures ? "%d check(s) FAILED\n" : "All algorithm tests passed\n", failures);
	return failures ? 1 : 0;
}
