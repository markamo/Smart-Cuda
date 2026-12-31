/*
 *  SMART CUDA 0.3: from a file to CPU or GPU memory, and back
 *
 *      auto land = smartLoad<float>("land.npy");          // on the GPU, with the shape of the file
 *      auto h = smartLoad<float, smartHost>("land.npy");  // on the CPU
 *      auto raw = smartLoad<short>("land.bin", 512, 256); // numbers without a shape
 *      smartLoad(land, "next.npy");                       // into memory that exists
 *      smartSave(land, "result.npy");                     // the ending decides: .npy, .csv, .txt, .bin, .raw, else a picture
 *
 *      smartTable table("flow.csv");
 *      auto flow = table.column<float>("flow");           // one column of a table
 *
 *  .npy files are those of numpy: a[z, y, x] there is a(x, y, z) here. Numbers of another type are converted, and it is an error if one does not fit.
 *
 *  Copyright (c) 2013-2026 Mark Amo-Boateng. MIT License, see LICENSE.
 */

#pragma once

#include "smartMemory.hpp"
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

SMART_BEGIN

namespace smartDetail
{
	// how numpy calls a type, and how many numbers are in an element
	template <typename T> struct NumpyType
	{
		static_assert(std::is_arithmetic<T>::value, "Smart CUDA: files have numbers, and types such as float3 or uchar4");
		typedef T Base;
		static const int lanes = 1;
		static std::string name()
		{
			const char kind = std::is_same<T, bool>::value ? 'b' : std::is_floating_point<T>::value ? 'f' : std::is_signed<T>::value ? 'i' : 'u';
			return std::string(sizeof(T) == 1 ? "|" : "<") + kind + std::to_string(sizeof(T));
		}
	};
	template <typename T, int n> struct NumpyLanes { typedef T Base; static const int lanes = n; static std::string name() { return NumpyType<T>::name(); } };
	template <> struct NumpyType<float2> : NumpyLanes<float, 2> {};
	template <> struct NumpyType<float3> : NumpyLanes<float, 3> {};
	template <> struct NumpyType<float4> : NumpyLanes<float, 4> {};
	template <> struct NumpyType<int2> : NumpyLanes<int, 2> {};
	template <> struct NumpyType<int3> : NumpyLanes<int, 3> {};
	template <> struct NumpyType<uchar4> : NumpyLanes<unsigned char, 4> {};

	inline int seekTo(FILE *f, long long place, int from = SEEK_SET)
	{
#ifdef _WIN32
		return _fseeki64(f, place, from);
#else
		return fseeko(f, (off_t)place, from);
#endif
	}
	inline long long placeIn(FILE *f)
	{
#ifdef _WIN32
		return _ftelli64(f);
#else
		return (long long)ftello(f);
#endif
	}

	struct OpenFile // closes itself
	{
		std::string path;
		FILE *f;
		OpenFile(const std::string &_path, const char *how) : path(_path), f(fopen(_path.c_str(), how)) { if (f == NULL) smartFail("cannot %s %s: %s", how[0] == 'r' ? "read" : "write", path.c_str(), strerror(errno)); }
		~OpenFile() { if (f != NULL) fclose(f); }
		OpenFile(const OpenFile &) = delete;
		OpenFile &operator=(const OpenFile &) = delete;
		long long size() // of all of it. it is at the start after this
		{
			const long long n = seekTo(f, 0, SEEK_END) == 0 ? placeIn(f) : -1;
			if (n < 0 || n == LLONG_MAX || seekTo(f, 0) != 0) smartFail("cannot read %s: it is not a normal file", path.c_str());
			return n;
		}
		void read(void *to, size_t bytes) { if (bytes > 0 && fread(to, 1, bytes, f) != bytes) smartFail("%s is not complete, or reading failed", path.c_str()); }
		void write(const void *from, size_t bytes) { if (bytes > 0 && fwrite(from, 1, bytes, f) != bytes) smartFail("writing %s failed: %s", path.c_str(), strerror(errno)); }
		void close() { FILE *g = f; f = NULL; if (fclose(g) != 0) smartFail("writing %s failed: %s", path.c_str(), strerror(errno)); }
	};

	// the start of a .npy file
	struct NumpyHeader { std::string type; std::vector<long long> shape; bool columnsFirst = false; long long start = 0; };
	inline NumpyHeader readNumpyHeader(FILE *file, const std::string &path)
	{
		NumpyHeader h;
		unsigned char first[12];
		if (fread(first, 1, 10, file) != 10 || memcmp(first, "\x93NUMPY", 6) != 0) smartFail("%s is not a .npy file", path.c_str());
		if (first[6] < 1 || first[6] > 3 || first[7] != 0) smartFail("%s has version %d.%d of the .npy format. 1.0, 2.0 and 3.0 can be read here", path.c_str(), first[6], first[7]);
		size_t length = first[8] + 256 * (size_t)first[9];
		h.start = 10;
		if (first[6] > 1)
		{
			if (fread(first + 10, 1, 2, file) != 2) smartFail("%s is not complete", path.c_str());
			length += ((size_t)first[10] << 16) + ((size_t)first[11] << 24);
			h.start = 12;
		}
		if (length > 1000000) smartFail("%s is not a .npy file", path.c_str());
		std::string text(length, ' ');
		if (fread(&text[0], 1, length, file) != length) smartFail("%s is not complete", path.c_str());
		h.start += (long long)length;
		// the header is a dictionary of Python with just three entries: {'descr': '<f4', 'fortran_order': False, 'shape': (3, 2, 4), }
		const char *c = text.c_str();
		auto skip = [&] { c += strspn(c, " \t\r\n"); };
		auto is = [&](char what) { skip(); if (*c != what) return false; c++; return true; };
		auto quoted = [&](std::string &s) {
			skip();
			const char quote = *c;
			if (quote != '\'' && quote != '"') return false;
			const char *end = strchr(c + 1, quote);
			if (end == NULL) return false;
			s.assign(c + 1, end);
			c = end + 1;
			return true;
		};
		auto ends = [&] { skip(); return *c == ',' || *c == '}'; }; // the end of a value
		auto broken = [&] { smartFail("%s has a header that is not complete, or damaged", path.c_str()); };
		std::string &found = h.type;
		std::vector<long long> &shape = h.shape;
		bool known[3] = {false, false, false}, &columnsFirst = h.columnsFirst;
		if (!is('{')) broken();
		while (!is('}'))
		{
			std::string key;
			if (!quoted(key)) broken();
			const int which = key == "descr" ? 0 : key == "fortran_order" ? 1 : key == "shape" ? 2 : -1;
			if (which < 0 || known[which] || !is(':')) broken();
			known[which] = true;
			if (which == 0)
			{
				if (!quoted(found) || !ends()) smartFail("%s has a type that cannot be read here", path.c_str());
			}
			else if (which == 1)
			{
				skip();
				columnsFirst = strncmp(c, "True", 4) == 0;
				if (!columnsFirst && strncmp(c, "False", 5) != 0) smartFail("%s does not say in which order its numbers are", path.c_str());
				c += columnsFirst ? 4 : 5;
				if (!ends()) smartFail("%s does not say in which order its numbers are", path.c_str());
			}
			else // (3,) or (3, 2, 4): numbers with commas between them, and one after a single number
			{
				bool good = is('('), comma = false;
				while (good && !is(')'))
				{
					char *next;
					good = *c >= '0' && *c <= '9' && !(*c == '0' && c[1] >= '0' && c[1] <= '9') && (shape.empty() || comma);
					if (!good) break;
					errno = 0;
					shape.push_back(strtoll(c, &next, 10));
					good = errno == 0;
					c = next;
					if (*c == 'L') c++; // Python 2
					comma = is(',');
				}
				if (!good || (shape.size() == 1 && !comma) || !ends()) smartFail("%s has a shape that cannot be read here", path.c_str());
			}
			if (!is(',') && *c != '}') broken();
		}
		skip();
		if (c != text.c_str() + text.size() || !known[0] || !known[1] || !known[2]) broken();
		return h;
	}
	// what np.save writes. the shape has x first
	inline std::string numpyHeaderOf(const std::string &type, const std::vector<long long> &n)
	{
		std::string text = "{'descr': '" + type + "', 'fortran_order': False, 'shape': (";
		for (size_t k = n.size(); k-- > 0;) text += std::to_string(n[k]) + (k > 0 ? ", " : n.size() == 1 ? "," : "");
		text += "), }";
		while ((10 + text.size() + 1) % 64 != 0) text += ' ';
		text += '\n';
		std::string all("\x93NUMPY\x01\x00", 8);
		all += (char)(text.size() & 255);
		all += (char)(text.size() >> 8);
		return all + text;
	}

	// ---- numbers of one type as another one. false if it does not fit
	template <typename To, typename From> bool convertNumber(From v, To &out)
	{
		if constexpr (std::is_same<To, From>::value) { out = v; return true; }
		else if constexpr (std::is_same<To, bool>::value) { out = v != 0; return v == 0 || v == 1; }
		else if constexpr (std::is_floating_point<To>::value)
		{
			if constexpr (std::is_floating_point<From>::value && sizeof(From) > sizeof(To))
			{
				typedef std::numeric_limits<To> Limits;
				const From most = (From)Limits::max();
				if (v - v == 0 && fabs(v) > most) // the largest float has the text 3.40282347e+38, which is a little more. it is rounded, up to half a step
				{
					if (fabs(v) - most >= std::ldexp((From)1, Limits::max_exponent - Limits::digits - 1)) return false; // it would become infinite
					out = v < 0 ? Limits::lowest() : Limits::max();
					return true;
				}
			}
			out = (To)v;
			return true;
		}
		else if constexpr (std::is_floating_point<From>::value)
		{
			if (!(v >= (From)std::numeric_limits<To>::lowest() && v < std::ldexp((From)1, std::numeric_limits<To>::digits)) || v != std::floor(v)) return false;
			out = (To)v;
			return true;
		}
		else
		{
			out = (To)v;
			return (From)out == v && (out < (To)1) == (v < (From)1); // the same number with the same sign
		}
	}
	inline float fromHalf(uint16_t h)
	{
		const int e = h >> 10 & 31, m = h & 1023;
		const float v = e == 0 ? std::ldexp((float)m, -24) : e < 31 ? std::ldexp((float)(m + 1024), e - 25) : m == 0 ? INFINITY : NAN;
		return h >> 15 ? -v : v;
	}

	struct Half { uint16_t bits; operator double() const { return fromHalf(bits); } };
	template <typename To> bool convertNumber(Half v, To &out) { return convertNumber(fromHalf(v.bits), out); }

	const smartSize filePiece = 8 << 20; // numbers that are read at once

	// gives pieces of numbers to an array anywhere, one after the other. straight into it if it is on the CPU
	template <typename T, int location>
	struct Filler
	{
		typedef typename NumpyType<T>::Base Base;
		smartMemory<T, location> &to;
		smartMemory<Base, smartPinnedHost> between;
		smartSize done = 0;
		explicit Filler(smartMemory<T, location> &_to) : to(_to) { if constexpr (location == smartUnified) smartWait(); }
		smartSize left() const { return to.size() * NumpyType<T>::lanes - done; }
		Base *room(smartSize n)
		{
			if constexpr (location != smartDevice) return (Base *)to.data() + done;
			else
			{
				if (between.size() < n) { auto fresh = smartOwn<Base, smartPinnedHost>(n); swap(between, fresh); }
				return between.data();
			}
		}
		void filled(smartSize n)
		{
			if constexpr (location == smartDevice)
			{
				smartOnDevice on(to.device());
				smartBorrow((Base *)to.data() + done, n) = between.slice(0, n);
			}
			done += n;
		}
	};
	template <typename Stored, typename T, int location>
	void readNumbers(OpenFile &file, bool turned, Filler<T, location> &to)
	{
		typedef typename Filler<T, location>::Base Base;
		std::vector<unsigned char> bytes;
		while (to.left() > 0)
		{
			const smartSize n = std::min(to.left(), filePiece);
			Base *out = to.room(n);
			if (std::is_same<Stored, Base>::value && !turned) file.read(out, (size_t)n * sizeof(Base));
			else
			{
				bytes.resize((size_t)n * sizeof(Stored));
				file.read(bytes.data(), bytes.size());
				bool good = true;
				smartSize wrong = 0;
				for (smartSize k = 0; k < n; k++)
				{
					Stored v;
					unsigned char *b = bytes.data() + k * sizeof(Stored);
					if (turned) std::reverse(b, b + sizeof(Stored));
					memcpy(&v, b, sizeof(v));
					if (!convertNumber(v, out[k]) && good) { good = false; wrong = k; }
				}
				if (!good)
				{
					Stored v;
					memcpy(&v, bytes.data() + wrong * sizeof(Stored), sizeof(v));
					smartFail("%s has the number %.17g, which does not fit into the type of the program. load it as another type, such as smartLoad<double>", file.path.c_str(), (double)v);
				}
			}
			to.filled(n);
		}
	}

	inline long long sizeOf(const std::string &path, const std::vector<long long> &n)
	{
		double size = 1;
		long long all = 1;
		for (long long k : n) { size *= (double)k; if (size > 1e15) smartFail("%s has an impossible size", path.c_str()); all *= k; }
		return all;
	}	// the shape of the program, if it gives one, or that of the file
	inline void useShape(const std::string &path, std::vector<long long> &n, const long long *wanted)
	{
		while (n.size() < 4) n.push_back(1);
		if (wanted == NULL) return;
		const long long has = n[0] * n[1] * n[2] * n[3], want = sizeOf(path, {wanted[0], wanted[1], wanted[2], wanted[3]});
		if (has != want) smartFail("%s has %lld elements, not %lld x %lld x %lld x %lld", path.c_str(), has, wanted[0], wanted[1], wanted[2], wanted[3]);
		n.assign(wanted, wanted + 4);
	}
	// new memory of this shape, or that of the program if it has as many elements
	template <typename T, int location>
	void prepare(const std::string &path, smartMemory<T, location> &a, const std::vector<long long> &n)
	{
		const long long size = n[0] * n[1] * n[2] * n[3];
		if (a.size() == 0)
		{
			if (size == 0) return;
			auto fresh = smartOwn<T, location>(n[0], n[1], n[2], n[3]);
			swap(a, fresh);
		}
		else if (a.size() != size) smartFail("%s has %lld elements, but the memory to load it into has %lld", path.c_str(), size, a.size());
	}

	// n has x first. with float3 and others, x are the numbers of an element
	template <typename T> void takeLanes(const std::string &path, std::vector<long long> &n)
	{
		if (NumpyType<T>::lanes == 1) return;
		if (n.empty() || n[0] != NumpyType<T>::lanes) smartFail("%s needs %d numbers in its last direction for this type", path.c_str(), NumpyType<T>::lanes);
		n.erase(n.begin());
	}

	template <typename T, int location>
	void loadNumpy(const std::string &path, smartMemory<T, location> &a, const long long *wanted)
	{
		OpenFile file(path, "rb");
		const long long bytes = file.size();
		const NumpyHeader h = readNumpyHeader(file.f, path);
		if (h.type.size() < 3) smartFail("%s has numbers of the type %s, which cannot be read here", path.c_str(), h.type.c_str());
		const std::string kind = h.type.substr(1);
		const bool turned = h.type[0] == '>';
		const int wide = atoi(kind.c_str() + 1);
		if (strchr("<>|=", h.type[0]) == NULL || (kind != "b1" && kind != "i1" && kind != "u1" && kind != "i2" && kind != "u2" && kind != "i4" && kind != "u4" && kind != "i8" && kind != "u8" && kind != "f2" && kind != "f4" && kind != "f8"))
			smartFail("%s has numbers of the type %s, which cannot be read here. in Python, a.astype(np.float32) changes it", path.c_str(), h.type.c_str());
		std::vector<long long> n(h.shape.rbegin(), h.shape.rend());
		const long long numbers = sizeOf(path, n);
		if ((bytes - h.start) / wide < numbers) smartFail("%s is not complete: it should have %lld numbers, and has %lld", path.c_str(), numbers, (bytes - h.start) / wide);
		const std::vector<long long> stored = n;
		takeLanes<T>(path, n);
		while (n.size() > 4 && n.back() == 1) n.pop_back();
		if (n.size() > 4) smartFail("%s has %d directions, and arrays have at most 4", path.c_str(), (int)n.size());
		useShape(path, n, wanted);
		prepare(path, a, n);
		if (numbers == 0) return;
		auto read = [&](auto &to) {
			if (kind == "b1" || kind == "u1") readNumbers<unsigned char>(file, false, to);
			else if (kind == "i1") readNumbers<signed char>(file, false, to);
			else if (kind == "i2") readNumbers<int16_t>(file, turned, to);
			else if (kind == "u2") readNumbers<uint16_t>(file, turned, to);
			else if (kind == "i4") readNumbers<int32_t>(file, turned, to);
			else if (kind == "u4") readNumbers<uint32_t>(file, turned, to);
			else if (kind == "i8") readNumbers<int64_t>(file, turned, to);
			else if (kind == "u8") readNumbers<uint64_t>(file, turned, to);
			else if (kind == "f2") readNumbers<Half>(file, turned, to);
			else if (kind == "f4") readNumbers<float>(file, turned, to);
			else readNumbers<double>(file, turned, to);
		};
		if (!h.columnsFirst || stored.size() < 2) { Filler<T, location> to(a); read(to); return; }
		// the first direction of numpy is the fastest one in this file: turn it around on the CPU
		typedef typename NumpyType<T>::Base Base;
		auto other = smartOwn<Base, smartHost>(numbers);
		{ Filler<Base, smartHost> to(other); read(to); }
		std::vector<long long> step(stored.size(), 1), at(stored.size(), 0);
		for (size_t k = stored.size() - 1; k-- > 0;) step[k] = step[k + 1] * stored[k + 1];
		Filler<T, location> to(a);
		long long from = 0;
		while (to.left() > 0)
		{
			const smartSize many = std::min(to.left(), filePiece);
			Base *out = to.room(many);
			for (smartSize i = 0; i < many; i++)
			{
				out[i] = other.data()[from];
				for (size_t k = 0; k < stored.size(); k++)
				{
					from += step[k];
					if (++at[k] < stored[k]) break;
					from -= step[k] * stored[k];
					at[k] = 0;
				}
			}
			to.filled(many);
		}
	}

	template <typename T, int location>
	void loadRaw(const std::string &path, smartMemory<T, location> &a, const long long *wanted)
	{
		OpenFile file(path, "rb");
		const long long bytes = file.size();
		if (bytes % (long long)sizeof(T) != 0) smartFail("%s has %lld bytes, which is no whole number of elements with %d bytes. is it another type?", path.c_str(), bytes, (int)sizeof(T));
		std::vector<long long> n = {bytes / (long long)sizeof(T)};
		useShape(path, n, wanted);
		prepare(path, a, n);
		Filler<T, location> to(a);
		readNumbers<typename NumpyType<T>::Base>(file, false, to);
	}

	// ---- text

	inline bool isBlank(char c) { return c == ' ' || c == '\t' || c == '\r'; }
	struct Cell { const char *from, *to; }; // without blanks and quotes around it
	// a line of a table in cells. between: the character between them, or a space for any number of blanks
	template <typename F> int cellsOf(const char *c, const char *end, char between, const F &each)
	{
		int n = 0;
		while (c < end && isBlank(end[-1]) && !(between == '\t' && end[-1] == '\t')) end--;
		if (between == ' ')
		{
			while (true)
			{
				while (c < end && isBlank(*c)) c++;
				if (c >= end) return n;
				const char *from = c;
				while (c < end && !isBlank(*c)) c++;
				each(n++, Cell{from, c});
			}
		}
		while (true)
		{
			while (c < end && isBlank(*c) && *c != between) c++;
			const char *from = c, *to;
			if (c < end && *c == '"')
			{
				from = ++c;
				while (c < end && (*c != '"' || (c + 1 < end && c[1] == '"'))) c += *c == '"' ? 2 : 1; // "" is a quote in the text
				to = c;
				while (c < end && *c != between) c++;
			}
			else
			{
				while (c < end && *c != between) c++;
				to = c;
				while (to > from && isBlank(to[-1])) to--;
			}
			each(n++, Cell{from, to});
			if (c >= end) return n;
			c++;
		}
	}
	enum CellKind { numberCell, emptyCell, textCell, tooLargeCell };
	// comma: 1,5 is one and a half
	template <typename T> CellKind readCell(Cell cell, bool comma, T &out)
	{
		const char *c = cell.from, *end = cell.to;
		auto is = [&](const char *word) { const size_t n = strlen(word); if ((size_t)(end - c) != n) return false; for (size_t k = 0; k < n; k++) if ((c[k] | 32) != word[k]) return false; return true; };
		auto missing = [&] { if constexpr (std::is_floating_point<T>::value) out = (T)NAN; return std::is_floating_point<T>::value ? numberCell : emptyCell; };
		if (c == end || is("nan") || is("na") || is("n/a") || is("null")) return missing();
		const bool minus = *c == '-';
		if (*c == '-' || *c == '+') c++;
		if (is("inf") || is("infinity")) return convertNumber(minus ? -INFINITY : INFINITY, out) ? numberCell : tooLargeCell;
		if (is("nan")) return missing();
		uint64_t digits = 0;
		int many = 0, shift = 0;
		bool any = false, point = false, exact = true;
		for (; c < end; c++)
		{
			if (*c >= '0' && *c <= '9')
			{
				any = true;
				if (many < 18) { digits = digits * 10 + (uint64_t)(*c - '0'); many += digits > 0; }
				else { exact = false; shift++; }
				if (point) shift--;
			}
			else if (!point && (*c == '.' || (comma && *c == ','))) point = true;
			else break;
		}
		if (!any) return textCell;
		if (c < end && (*c == 'e' || *c == 'E'))
		{
			c++;
			const bool down = c < end && *c == '-';
			if (c < end && (*c == '-' || *c == '+')) c++;
			if (c >= end) return textCell;
			int e = 0;
			for (; c < end && *c >= '0' && *c <= '9'; c++) if (e < 100000) e = e * 10 + (*c - '0');
			shift += down ? -e : e;
		}
		if (c != end) return textCell;
		if (exact && shift == 0) return (minus ? convertNumber(-(int64_t)digits, out) : convertNumber((int64_t)digits, out)) ? (minus && digits == 0 && std::is_floating_point<T>::value ? (out = (T)-0.0, numberCell) : numberCell) : tooLargeCell;
		if (!exact && std::is_integral<T>::value && !point) // more than 18 digits
		{
			const std::string text(cell.from, cell.to);
			errno = 0;
			if (text.find_first_of("eE") == std::string::npos)
			{
				if (minus) { const long long v = strtoll(text.c_str(), NULL, 10); return errno == 0 && convertNumber(v, out) ? numberCell : tooLargeCell; }
				const unsigned long long v = strtoull(text.c_str(), NULL, 10);
				return errno == 0 && convertNumber(v, out) ? numberCell : tooLargeCell;
			}
		}
		static const double tens[] = {1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
		double v;
		if (exact && digits <= (1ull << 53) && shift >= -22 && shift <= 22) v = shift < 0 ? (double)digits / tens[-shift] : (double)digits * tens[shift]; // both are exact, so this is rounded once
		else
		{
			std::string text(cell.from, cell.to);
			const size_t point = text.find(comma && text.find('.') == std::string::npos ? ',' : '.');
			if (point != std::string::npos) text.replace(point, 1, DecimalPoint().text);
			v = fabs(strtod(text.c_str(), NULL));
			if (v == INFINITY || (v == 0 && digits > 0 && std::is_integral<T>::value)) return tooLargeCell; // 1e-500 is not 0
		}
		return convertNumber(minus ? -v : v, out) ? numberCell : tooLargeCell;
	}

	// a line without the cells in quotes, to see what is between the cells
	inline std::string withoutQuotes(const char *c, const char *end)
	{
		std::string rest;
		bool starts = true; // of a cell. a quote in the middle is only a letter
		while (c < end)
		{
			if (starts && *c == '"') { for (c++; c < end && *c != '"'; c++) {} if (c < end) c++; starts = c < end && *c == '"'; continue; }
			starts = *c == ';' || *c == ',' || *c == '\t' || *c == ' ';
			rest += *c++;
		}
		return rest;
	}

	// the text of a file, and where its rows are
	struct TableText
	{
		std::string path, text;
		std::vector<size_t> rows;       // where each one starts. without the title, empty lines and comments
		std::vector<std::string> names; // of the columns, empty without a title
		std::vector<int> lines;         // their numbers in the file, for messages
		char between = ',';
		int columns = 0;

		bool comma() const { return between == ';'; }
		const char *endOf(size_t row) const { const char *from = text.data() + rows[row], *end = (const char *)memchr(from, '\n', text.size() - rows[row]); return end != NULL ? end : text.data() + text.size(); }

		explicit TableText(const std::string &_path) : path(_path)
		{
			OpenFile file(path, "rb");
			text.resize((size_t)file.size());
			file.read(&text[0], text.size());
			size_t at = text.compare(0, 3, "\xEF\xBB\xBF") == 0 ? 3 : 0; // of some editors
			int line = 0;
			std::string title;
			for (size_t end; at < text.size(); at = end + 1)
			{
				end = text.find('\n', at);
				if (end == std::string::npos) end = text.size();
				line++;
				size_t c = at;
				while (c < end && isBlank(text[c])) c++;
				if (c == end) { if (text.find('\t', at) >= end) continue; } // an empty line. one with tabs has empty cells
				else if (text[c] == '#') { if (rows.empty()) title.assign(text, c + 1, end - c - 1); continue; }
				if (memchr(&text[at], 0, end - at) != NULL) smartFail("%s is not a text file", path.c_str());
				rows.push_back(at); lines.push_back(line);
			}
			if (rows.empty()) return;
			// what is between the cells, from the last row: the first can be a title
			{
				const std::string last = withoutQuotes(text.data() + rows.back(), endOf(rows.size() - 1));
				between = last.find(';') != std::string::npos ? ';' : last.find('\t') != std::string::npos ? '\t' : last.find(',') != std::string::npos ? ',' : last.find_first_of(" ") != std::string::npos ? ' ' : ',';
				if (between == ',' && last.find(',') == std::string::npos) { const std::string first = withoutQuotes(text.data() + rows[0], endOf(0)); if (first.find(';') != std::string::npos) between = ';'; }
			}
			// a title has a cell with text above one that has none
			std::vector<bool> isText;
			std::vector<std::string> cells;
			columns = cellsOf(text.data() + rows[0], endOf(0), between, [&](int, Cell c) { double v; isText.push_back(readCell(c, comma(), v) == textCell); cells.emplace_back(c.from, c.to); });
			bool titled = false, allText = true;
			for (bool t : isText) allText = allText && t;
			if (rows.size() > 1) cellsOf(text.data() + rows[1], endOf(1), between, [&](int k, Cell c) { double v; if (k < columns && isText[(size_t)k] && readCell(c, comma(), v) != textCell) titled = true; });
			else titled = allText;
			if (titled) { names = cells; rows.erase(rows.begin()); lines.erase(lines.begin()); }
			else if (!title.empty()) // a comment above the numbers, as from np.savetxt
			{
				std::vector<std::string> found;
				cellsOf(title.data(), title.data() + title.size(), between, [&](int, Cell c) { found.emplace_back(c.from, c.to); });
				if ((int)found.size() == columns) names = found;
			}
		}

		// all numbers, or only one column, to out: row after row. on all cores, if the program is compiled with OpenMP
		template <typename T> void read(T *out, int only = -1) const
		{
			const long long n = (long long)rows.size();
			long long wrong = n; // the first row with a problem
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n > 1000)
#endif
			for (long long row = 0; row < n; row++)
			{
				bool good = true;
				const int cells = cellsOf(text.data() + rows[(size_t)row], endOf((size_t)row), between, [&](int k, Cell c) {
					if (k >= columns || (only >= 0 && k != only)) return;
					T v = T();
					if (readCell(c, comma(), v) == numberCell) out[only >= 0 ? row : row * columns + k] = v; else good = false;
				});
				if (good && cells == columns) continue;
#ifdef _OPENMP
#pragma omp critical(smartTableProblem)
#endif
				if (row < wrong) wrong = row;
			}
			if (wrong == n) return;
			const char *from = text.data() + rows[(size_t)wrong], *end = endOf((size_t)wrong);
			const int line = lines[(size_t)wrong], cells = cellsOf(from, end, between, [](int, Cell) {});
			if (cells != columns) smartFail("line %d of %s has %d cells, and the first row has %d", line, path.c_str(), cells, columns);
			cellsOf(from, end, between, [&](int k, Cell c) {
				T v = T();
				if (only >= 0 && k != only) return;
				const CellKind kind = readCell(c, comma(), v);
				if (kind == numberCell) return;
				const std::string cell(c.from, std::min(c.to, c.from + 40));
				if (kind == emptyCell) smartFail("line %d of %s has no number in column %d, and whole numbers cannot be missing. load it as float", line, path.c_str(), k + 1);
				if (kind == tooLargeCell) smartFail("line %d of %s has the number %s in column %d, which does not fit into the type of the program", line, path.c_str(), cell.c_str(), k + 1);
				smartFail("line %d of %s has the text \"%s\" in column %d. for tables with text: smartTable table(\"%s\"); table.column<float>(...)", line, path.c_str(), cell.c_str(), k + 1, path.c_str());
			});
		}
	};
	template <typename T, int location>
	void loadText(const std::string &path, smartMemory<T, location> &a, const long long *wanted)
	{
		typedef typename NumpyType<T>::Base Base;
		const TableText table(path);
		std::vector<long long> n = {table.columns, (long long)table.rows.size()};
		if (NumpyType<T>::lanes == 1 && n[0] == 1) n = {n[1]}; // one column
		takeLanes<T>(path, n);
		useShape(path, n, wanted);
		prepare(path, a, n);
		if (a.size() == 0) return;
		if constexpr (location == smartDevice)
		{
			auto numbers = smartOwn<Base, smartPinnedHost>(a.size() * NumpyType<T>::lanes);
			table.read(numbers.data());
			smartOnDevice on(a.device());
			smartBorrow((Base *)a.data(), numbers.size()) = numbers;
		}
		else
		{
			if constexpr (location == smartUnified) smartWait();
			table.read((Base *)a.data());
		}
	}

	inline std::string endingOf(const std::string &path)
	{
		const size_t dot = path.find_last_of("./\\");
		std::string e = dot == std::string::npos || path[dot] != '.' ? "" : path.substr(dot);
		for (char &c : e) if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
		return e;
	}
	inline bool isNumberFile(const std::string &path) { const std::string e = endingOf(path); return e == ".npy" || e == ".csv" || e == ".txt" || e == ".bin" || e == ".raw"; }

	template <typename T, int location>
	void loadFile(const std::string &path, smartMemory<T, location> &a, const long long *wanted)
	{
		static_assert(!std::is_const<T>::value, "Smart CUDA: this memory is read-only");
		const std::string e = endingOf(path);
		if (e == ".npy") loadNumpy(path, a, wanted);
		else if (e == ".csv" || e == ".txt") loadText(path, a, wanted);
		else if (e == ".bin" || e == ".raw") loadRaw(path, a, wanted);
		else smartFail("cannot load %s: files can be .npy, .csv, .txt, .bin and .raw", path.c_str());
	}

	// numbers of an array, for the endings above
	template <typename T, int location>
	void saveNumbers(const smartMemory<T, location> &a, const std::string &path)
	{
		typedef NumpyType<typename std::remove_const<T>::type> Type;
		typedef typename Type::Base Base;
		const std::string e = endingOf(path);
		const bool text = e == ".csv" || e == ".txt";
		if (text && (a.sizeZ() > 1 || a.sizeW() > 1 || (Type::lanes > 1 && a.sizeY() > 1))) smartFail("%s can only have rows and columns. save this array as .npy, or one slice of it", path.c_str());
		const smartSize wide = Type::lanes > 1 ? Type::lanes : a.sizeY() > 1 ? a.sizeX() : 1; // of a row
		if constexpr (location == smartUnified) smartWait();
		OpenFile file(path, "wb");
		if (e == ".npy")
		{
			std::vector<long long> n;
			if (Type::lanes > 1) n.push_back(Type::lanes);
			const long long sides[4] = {a.sizeX(), a.sizeY(), a.sizeZ(), a.sizeW()};
			int last = 3;
			while (last > 0 && sides[last] == 1) last--;
			n.insert(n.end(), sides, sides + last + 1);
			const std::string header = numpyHeaderOf(Type::name(), n);
			file.write(header.data(), header.size());
		}
		const smartSize all = a.size() * Type::lanes;
		smartMemory<Base, smartPinnedHost> between;
		if constexpr (location == smartDevice) if (all > 0) { auto fresh = smartOwn<Base, smartPinnedHost>(std::min(all, filePiece)); swap(between, fresh); }
		for (smartSize done = 0; done < all;)
		{
			const smartSize n = std::min(all - done, filePiece);
			const Base *from = (const Base *)a.data() + done;
			if constexpr (location == smartDevice)
			{
				smartOnDevice on(a.device());
				between.slice(0, n) = smartBorrow(from, n);
				from = between.data();
			}
			if (!text) file.write(from, (size_t)n * sizeof(Base));
			else
			{
				// each part becomes text on one core, and they are written in order
				const long long part = 65536, parts = (n + part - 1) / part;
				std::vector<std::string> lines((size_t)parts);
				const std::string point = DecimalPoint().text;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (parts > 1)
#endif
				for (long long p = 0; p < parts; p++)
					for (smartSize k = p * part; k < std::min(n, (p + 1) * part); k++)
					{
						char number[40];
						if constexpr (std::is_floating_point<Base>::value) snprintf(number, sizeof(number), sizeof(Base) == 4 ? "%.9g" : "%.17g", (double)from[k]);
						else if constexpr (std::is_signed<Base>::value) snprintf(number, sizeof(number), "%lld", (long long)from[k]);
						else snprintf(number, sizeof(number), "%llu", (unsigned long long)from[k]);
						const char *other = point == "." ? NULL : strstr(number, point.c_str());
						if (other == NULL) lines[(size_t)p] += number;
						else (lines[(size_t)p].append(number, (size_t)(other - number)) += '.') += other + point.size();
						lines[(size_t)p] += (done + k + 1) % wide == 0 ? '\n' : e == ".csv" ? ',' : ' ';
					}
				for (const std::string &line : lines) file.write(line.data(), line.size());
			}
			done += n;
		}
		file.close();
	}
}

// a file as new memory on the current GPU, or with smartLoad<float, smartHost> on the CPU. it has the shape of the file:
// .npy as in numpy, .csv and .txt have columns in x and rows in y, and .bin and .raw are numbers of the type T without a shape
template <typename T, int location = smartDevice>
[[nodiscard]] smartMemory<T, location> smartLoad(const std::string &path)
{
	smartMemory<T, location> a;
	smartDetail::loadFile(path, a, NULL);
	return a;
}
// with another shape. the number of elements must be that of the file
template <typename T, int location = smartDevice>
[[nodiscard]] smartMemory<T, location> smartLoad(const std::string &path, smartSize x, smartSize y = 1, smartSize z = 1, smartSize w = 1)
{
	if (x < 0 || y < 0 || z < 0 || w < 0) smartFail("a size cannot be negative");
	smartMemory<T, location> a;
	const long long shape[4] = {x, y, z, w};
	smartDetail::loadFile(path, a, shape);
	return a;
}
// into memory that exists, also a slice. it keeps its shape
template <typename T, int location>
void smartLoad(smartMemory<T, location> &a, const std::string &path) { smartDetail::loadFile(path, a, NULL); }
template <typename T, int location>
void smartLoad(smartMemory<T, location> &&a, const std::string &path) { smartDetail::loadFile(path, a, NULL); }

// a table with names for its columns, and also with text in some of them
class smartTable
{
	smartDetail::TableText table;

public:
	explicit smartTable(const std::string &path) : table(path) {}
	smartSize rows() const { return (smartSize)table.rows.size(); }
	int columns() const { return table.columns; }
	const std::vector<std::string> &names() const { return table.names; } // empty if the file has no title

	// by number, from 0. empty cells are NaN
	template <typename T, int location = smartDevice>
	[[nodiscard]] smartMemory<T, location> column(int k) const
	{
		if (table.columns == 0) smartFail("%s has no columns", table.path.c_str());
		if (k < 0 || k >= table.columns) smartFail("%s has the columns 0 to %d, not %d", table.path.c_str(), table.columns - 1, k);
		smartMemory<T, location> a;
		if (rows() == 0) return a;
		std::vector<T> v((size_t)rows());
		table.read(v.data(), k);
		a = v;
		return a;
	}
	template <typename T, int location = smartDevice>
	[[nodiscard]] smartMemory<T, location> column(const char *name) const
	{
		std::string all;
		for (size_t k = 0; k < table.names.size(); k++)
		{
			if (table.names[k] == name) return column<T, location>((int)k);
			all += (k > 0 ? ", " : "") + table.names[k];
		}
		smartFail("%s has no column \"%s\"%s%s", table.path.c_str(), name, all.empty() ? ". it has no title, so use numbers: column<float>(0)" : ". it has: ", all.c_str());
	}
};

SMART_END
