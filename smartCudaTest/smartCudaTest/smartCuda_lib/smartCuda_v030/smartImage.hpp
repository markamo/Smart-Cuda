/*
 *  SMART CUDA 0.3.5: looking at data without a window
 *
 *      smartSave(a, "a.png");          // 1D or 2D data as a picture
 *      smartStats s = smartMeasure(a); // s.low, s.high, s.mean, s.bad
 *      a.print("flow");                // its shape, type, size, place and values, in one line
 *      smartSave(smartTiles(v), "v.png"); // all planes of 3D data, side by side
 */

#pragma once

#include "smartLaunch.hpp"
#include "smartFiles.hpp"
#include <cmath>
#include <string>

SMART_BEGIN

// how values become colors: smartHeat is black - purple - orange - yellow, smartGray is black - white
enum smartColors { smartHeat, smartGray };

// NaN and infinity are counted in bad, and left out of the rest
struct smartStats
{
	double low, high, sum, mean;
	smartSize count, bad;

	smartAnywhere void clear() { low = INFINITY; high = -INFINITY; sum = 0; mean = 0; count = 0; bad = 0; }
	smartAnywhere void add(double v)
	{
		if (!(v - v == 0)) { bad++; return; }
		if (v < low) low = v;
		if (v > high) high = v;
		sum += v;
		count++;
	}
	smartAnywhere void join(const smartStats &other)
	{
		if (other.low < low) low = other.low;
		if (other.high > high) high = other.high;
		sum += other.sum; count += other.count; bad += other.bad;
	}
};

namespace smartDetail
{
#ifdef SMART_CUDA
	template <typename T>
	__global__ void statsKernel(smartView<T> data, smartView<smartStats, smartWrite> results)
	{
		__shared__ smartStats parts[256];
		smartStats mine;
		mine.clear();
		for (smartSize i = smartX(); i < data.size(); i += (smartSize)gridDim.x * blockDim.x) mine.add((double)+data[i]); // +: see scanGroup
		parts[threadIdx.x] = mine;
		for (unsigned int half = blockDim.x / 2; half > 0; half /= 2)
		{
			__syncthreads();
			if (threadIdx.x < half) parts[threadIdx.x].join(parts[threadIdx.x + half]);
		}
		if (threadIdx.x == 0) results[blockIdx.x] = parts[0];
	}
	template <typename T>
	smartStats measureDevice(const smartMemory<T> &data)
	{
		typedef typename std::remove_const<T>::type Value;
		smartStats all;
		all.clear();
		if (data.size() == 0) return all;
		smartOnDevice on(data.device());
		smartSize blocks = data.size() / 4096 + 1;
		if (blocks > 256) blocks = 256;
		auto results = smartOwn<smartStats>(blocks);
		smartLaunch(statsKernel<Value>, blocks * 256, data, results);
		for (const smartStats &part : results.toVector()) all.join(part);
		return all;
	}
#endif
	template <typename T>
	smartStats measureHost(const T *data, smartSize size)
	{
		smartStats results[hostParts], all;
		inParts(size, [&](int part, smartSize from, smartSize to) {
			smartStats mine;
			mine.clear();
			for (smartSize i = from; i < to; i++) mine.add((double)data[i]);
			results[part] = mine;
		});
		all.clear();
		for (int part = 0; part < partsFor(size); part++) all.join(results[part]);
		return all;
	}

	// "inferno", as a polynomial fit
	smartAnywhere inline uchar4 heatColor(float t)
	{
		const float c[7][3] = {
			{0.0002189f, 0.0016510f, -0.0194809f}, {0.1065134f, 0.5639564f, 3.9327124f}, {11.6024931f, -3.9728540f, -15.9423941f},
			{-41.7039961f, 17.4363989f, 44.3541452f}, {77.1629357f, -33.4023589f, -81.8073093f}, {-71.3194282f, 32.6260643f, 73.2095199f},
			{25.1311262f, -12.2426690f, -23.0703250f}};
		unsigned char rgb[3];
		for (int i = 0; i < 3; i++)
		{
			float v = 0;
			for (int p = 6; p >= 0; p--) v = v * t + c[p][i];
			v = v < 0 ? 0 : v > 1 ? 1 : v;
			rgb[i] = (unsigned char)(v * 255 + 0.5f);
		}
		return make_uchar4(rgb[0], rgb[1], rgb[2], 255);
	}

	struct Range { float low, high; };

	// 0 at the low end, 1 at the high end, -1 for NaN
	smartAnywhere inline float scaled(float v, Range r)
	{
		if (v != v) return -1;
		float t = r.high > r.low ? (v - r.low) / (r.high - r.low) : 0.0f;
		return t < 0 ? 0.0f : t > 1 ? 1.0f : t;
	}
	smartAnywhere inline uchar4 colorOf(float t, smartColors colors)
	{
		if (t < 0) return colors == smartGray ? make_uchar4(200, 0, 60, 255) : make_uchar4(128, 128, 128, 255); // NaN
		if (colors == smartHeat) return heatColor(t);
		unsigned char g = (unsigned char)(t * 255 + 0.5f);
		return make_uchar4(g, g, g, 255);
	}

	template <typename T>
	smartCompute colorKernel(smartView<T> data, smartView<uchar4, smartWrite> pixels, Range range, smartColors colors)
	{
		smartSize i = smartX();
		if (i < data.size()) pixels[i] = colorOf(scaled((float)data[i], range), colors);
	}

	// writes a PNG file, without compression
	class Png
	{
		FILE *file;
		unsigned int table[256], crc = 0, a = 1, b = 0;

		void raw(const unsigned char *data, size_t size)
		{
			if (fwrite(data, 1, size, file) != size) failed = true;
			for (size_t i = 0; i < size; i++) crc = table[(crc ^ data[i]) & 255] ^ (crc >> 8);
		}
		void number(unsigned int v) { unsigned char d[4] = {(unsigned char)(v >> 24), (unsigned char)(v >> 16), (unsigned char)(v >> 8), (unsigned char)v}; raw(d, 4); }
		void begin(const char *type, size_t size) { number((unsigned int)size); crc = 0xFFFFFFFFu; raw((const unsigned char *)type, 4); }
		void end() { number(crc ^ 0xFFFFFFFFu); }
	public:
		bool failed = false;
		explicit Png(FILE *_file) : file(_file)
		{
			for (unsigned int i = 0; i < 256; i++)
			{
				unsigned int c = i;
				for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
				table[i] = c;
			}
		}
		void write(const uchar4 *pixels, smartSize w, smartSize h)
		{
			const unsigned char signature[8] = {137, 80, 78, 71, 13, 10, 26, 10}, format[5] = {8, 2, 0, 0, 0}, zlib[2] = {0x78, 1};
			raw(signature, 8);
			begin("IHDR", 13); number((unsigned int)w); number((unsigned int)h); raw(format, 5); end();
			std::vector<unsigned char> row((size_t)(w * 3 + 1));
			for (smartSize y = 0; y < h; y++) // one chunk for each row, in blocks of at most 65535 bytes
			{
				for (smartSize x = 0; x < w; x++)
				{
					uchar4 p = pixels[y * w + x];
					row[x * 3 + 1] = p.x; row[x * 3 + 2] = p.y; row[x * 3 + 3] = p.z;
				}
				for (unsigned char v : row) { a = (a + v) % 65521; b = (b + a) % 65521; }
				size_t blocks = (row.size() + 65534) / 65535;
				begin("IDAT", row.size() + blocks * 5 + (y == 0 ? 2 : 0) + (y == h - 1 ? 4 : 0));
				if (y == 0) raw(zlib, 2);
				for (size_t at = 0; at < row.size(); at += 65535)
				{
					size_t size = row.size() - at < 65535 ? row.size() - at : 65535;
					bool last = y == h - 1 && at + size == row.size();
					unsigned char head[5] = {(unsigned char)last, (unsigned char)size, (unsigned char)(size >> 8), (unsigned char)~size, (unsigned char)(~size >> 8)};
					raw(head, 5);
					raw(&row[at], size);
				}
				if (y == h - 1) number(b << 16 | a);
				end();
			}
			begin("IEND", 0); end();
		}
	};

	// saves as .ppm if the name ends with that, and as .png otherwise
	inline void savePixels(const char *path, const uchar4 *pixels, smartSize w, smartSize h)
	{
		FILE *file = fopen(path, "wb");
		if (file == NULL) smartFail("cannot write %s", path);
		size_t length = strlen(path);
		bool failed = false;
		if (length > 4 && strcmp(path + length - 4, ".ppm") == 0)
		{
			fprintf(file, "P6\n%lld %lld\n255\n", w, h);
			for (smartSize i = 0; i < w * h; i++) { fputc(pixels[i].x, file); fputc(pixels[i].y, file); fputc(pixels[i].z, file); }
			failed = ferror(file) != 0;
		}
		else
		{
			Png png(file);
			png.write(pixels, w, h);
			failed = png.failed;
		}
		if (fclose(file) != 0 || failed) smartFail("cannot write %s", path);
	}

	template <typename T, int location>
	void checkPicture(const smartMemory<T, location> &data)
	{
		static_assert(std::is_arithmetic<typename std::remove_const<T>::type>::value, "Smart CUDA: only numbers can be shown");
		if (data.size() == 0) smartFail("there is no data to show");
		if (data.sizeZ() > 1 || data.sizeW() > 1) smartFail("only 1D and 2D data can be shown. use slice() to show one plane");
	}
}

// the smallest, largest and average value
template <typename T, int location>
smartStats smartMeasure(const smartMemory<T, location> &data)
{
	smartStats all;
#ifdef SMART_CUDA
	if constexpr (location == smartDevice) all = smartDetail::measureDevice(data);
	else if constexpr (location == smartUnified) all = smartDetail::measureDevice(smartDetail::asDevice(data));
	else
#endif
	{
		smartDetail::beforeReading<location>();
		all = smartDetail::measureHost(data.data(), data.size());
	}
	all.mean = all.count > 0 ? all.sum / all.count : NAN;
	return all;
}

namespace smartDetail
{
	template <typename T> std::string typeText()
	{
		typedef typename std::remove_const<T>::type V;
		if constexpr (std::is_same<V, float>::value) return "float";
		else if constexpr (std::is_same<V, double>::value) return "double";
		else if constexpr (std::is_same<V, bool>::value) return "bool";
		else if constexpr (std::is_integral<V>::value)
			return std::string(std::is_signed<V>::value ? "" : "unsigned ") + (sizeof(V) == 1 ? "char" : sizeof(V) == 2 ? "short" : sizeof(V) == 4 ? "int" : "long long");
		else if constexpr (std::is_same<V, float2>::value) return "float2";
		else if constexpr (std::is_same<V, float3>::value) return "float3";
		else if constexpr (std::is_same<V, float4>::value) return "float4";
		else if constexpr (std::is_same<V, uchar4>::value) return "uchar4";
		else return "elements of " + std::to_string(sizeof(V)) + " bytes";
	}
	// one line about an array, for a.print()
	template <typename T, int location>
	std::string describe(const smartMemory<T, location> &a, const char *name)
	{
		std::string all = name != NULL && *name != 0 ? std::string(name) + ": " : std::string();
		const smartSize n[4] = {a.sizeX(), a.sizeY(), a.sizeZ(), a.sizeW()};
		int directions = 4;
		while (directions > 1 && n[directions - 1] == 1) directions--;
		for (int k = 0; k < directions; k++) all += (k > 0 ? " x " : "") + std::to_string(n[k]);
		all += " " + typeText<T>();
		if (a.size() == 0) return all + ", empty";
		double bytes = (double)a.size() * sizeof(T);
		int unit = 0;
		while (bytes >= 1024 && unit < 4) { bytes /= 1024; unit++; }
		static const char *units[] = {"bytes", "KB", "MB", "GB", "TB"};
		all += std::string(", ") + NumberText(unit == 0 ? "%.0f" : bytes < 10 ? "%.2f" : "%.1f", bytes).text + " " + units[unit];
		all += location == smartDevice ? " on GPU " + std::to_string(a.device()) : location == smartHost ? " on the CPU" : location == smartPinnedHost ? " on the CPU, pinned" : " for the CPU and the GPU";
		if constexpr (std::is_arithmetic<typename std::remove_const<T>::type>::value)
		{
			const smartStats s = smartMeasure(a);
			if (s.count > 0) all += std::string(", from ") + NumberText("%.6g", s.low).text + " to " + NumberText("%.6g", s.high).text + ", mean " + NumberText("%.6g", s.mean).text;
			if (s.bad > 0) all += ", " + std::to_string(s.bad) + " NaN or infinite";
		}
		return all;
	}
	template <typename T, int location> void print(const smartMemory<T, location> &a, const char *name) { printf("%s\n", describe(a, name).c_str()); }

	// without a range, the smallest and largest values are used
	template <typename T, int location>
	Range rangeOf(const smartMemory<T, location> &data, float low, float high)
	{
		if (low == low && high == high) return Range{low, high};
		smartStats s = smartMeasure(data);
		return Range{low == low ? low : (float)s.low, high == high ? high : (float)s.high};
	}
}

namespace smartDetail
{
	template <typename T>
	smartCompute tilesKernel(smartView<T> data, smartView<T, smartWrite> tiles, smartSize columns, T empty)
	{
		const smartSize i = smartX(), j = smartY();
		if (i >= tiles.sizeX() || j >= tiles.sizeY()) return;
		const smartSize w = data.sizeX(), h = data.sizeY(), plane = i / w + columns * (j / h);
		tiles(i, j) = plane < data.sizeZ() * data.sizeW() ? data[i % w + w * (j % h + h * plane)] : empty;
	}
}

// all planes of 3D or 4D data next to each other in a new 2D array, to look at them: smartSave(smartTiles(a), "a.png").
// the first plane is at the top left. places without a plane get the value empty
template <typename T, int location>
[[nodiscard]] smartMemory<typename std::remove_const<T>::type, location> smartTiles(const smartMemory<T, location> &data, smartSize columns = 0, typename std::remove_const<T>::type empty = {})
{
	typedef typename std::remove_const<T>::type Value;
	static_assert(location != smartHost, "Smart CUDA: copy the data to the GPU first");
	if (data.size() == 0) smartFail("there is no data to show");
	if (columns < 0) smartFail("the number of columns cannot be negative");
	const smartSize planes = data.sizeZ() * data.sizeW();
	if (columns == 0) while (columns * columns < planes) columns++;
	if (columns > planes) columns = planes;
	smartOnDevice on(location == smartDevice ? data.device() : smartCurrentDevice());
	auto tiles = smartOwn<Value, location>(data.sizeX() * columns, data.sizeY() * ((planes + columns - 1) / columns));
	smartDetail::beforeUsing<location>();
	smartLaunch(smartDetail::tilesKernel<Value>, tiles.shape(), data, tiles, columns, empty);
	return tiles;
}

// saves 1D or 2D data as a .png or .ppm picture, one pixel for each element, with row 0 at the top.
// or the numbers of any array, if the path ends with .npy, .csv, .txt, .bin or .raw: see smartFiles.hpp
template <typename T, int location>
void smartSave(const smartMemory<T, location> &data, const char *path, float low = NAN, float high = NAN, smartColors colors = smartHeat)
{
	if (smartDetail::isNumberFile(path)) { smartDetail::saveNumbers(data, path); return; }
	if constexpr (!std::is_arithmetic<typename std::remove_const<T>::type>::value) smartFail("cannot save %s: only numbers can be shown as a picture. this array can be saved as .npy or .bin", path);
	else
	{
		smartDetail::checkPicture(data);
		smartDetail::Range range = smartDetail::rangeOf(data, low, high);
		std::vector<uchar4> pixels((size_t)data.size());
		smartDetail::beforeReading<location>();
		if constexpr (location == smartDevice)
		{
			smartOnDevice on(data.device());
			auto colored = smartOwn<uchar4>(data.size());
			smartLaunch(smartDetail::colorKernel<typename std::remove_const<T>::type>, data.size(), data, colored, range, colors);
			smartBorrow(pixels) = colored;
		}
		else
			for (smartSize i = 0; i < data.size(); i++) pixels[i] = smartDetail::colorOf(smartDetail::scaled((float)data(i), range), colors);
		smartDetail::savePixels(path, pixels.data(), data.sizeX(), data.sizeY());
	}
}

SMART_END
