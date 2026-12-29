/*
 *  SMART CUDA 0.3: saves the data of a simulation in the background, and reads it back.
 *
 *      smartRecorder record("heat.npy");
 *      for (...) { smartLaunch(...); if (step % 100 == 0) record.add(now); } // returns while the disk still works
 *      record.finish();
 *
 *      smartRecording<float> saved("heat.npy");
 *      page[0].image(saved.step(0), "heat");
 *      saved.step(k);                                                        // the page shows step k now
 *
 *  The files are those of numpy: np.load("heat.npy", mmap_mode="r")[step, y, x].
 *  An array goes to other memory of the GPU, which is quick, from there to the CPU while the next kernels run, and a thread writes it.
 *
 *  Copyright (c) 2013-2026 Mark Amo-Boateng. MIT License, see LICENSE.
 */

#pragma once

#include "smartMemory.hpp"
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

SMART_BEGIN

// what add() does when the disk is slower than the simulation, and the queue is full
enum smartWhenFull { smartWaitIfFull, smartSkipIfFull };

namespace smartDetail
{
	// how numpy calls a type, and how many of them are in an element
	template <typename T> struct NumpyType
	{
		static_assert(std::is_arithmetic<T>::value, "Smart CUDA: only numbers and types such as float3 or uchar4 can be recorded");
		static const int lanes = 1;
		static std::string name()
		{
			const char kind = std::is_same<T, bool>::value ? 'b' : std::is_floating_point<T>::value ? 'f' : std::is_signed<T>::value ? 'i' : 'u';
			return std::string(sizeof(T) == 1 ? "|" : "<") + kind + std::to_string(sizeof(T));
		}
	};
	template <typename T, int n> struct NumpyLanes { static const int lanes = n; static std::string name() { return NumpyType<T>::name(); } };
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
	const int numpyHeader = 256; // bytes before the data
}

class smartRecorder
{
	struct Slot // one array on its way to the disk
	{
		void *between = NULL, *onCpu = NULL;
		std::unique_ptr<smartDetail::Mark> copied, arrived; // empty: it was on the CPU already
		bool sent = false;
	};
	std::string path;
	smartWhenFull whenFull;
	std::vector<Slot> slots;
	FILE *file = NULL;
	int device = -1; // of the slots. -1: the arrays are on the CPU
	std::string typeName, shape; // of an element, and as numpy writes it, without the steps
	smartSize n[4] = {0, 0, 0, 0};
	size_t bytes = 0;

	std::thread writer;
	std::mutex lock;
	std::condition_variable changed;
	std::deque<int> free, full; // slots
	bool stopping = false, ended = false;
	std::string problem;
	long long written = 0, asked = 0, left = 0;

	void writeHeader(long long steps)
	{
		char text[smartDetail::numpyHeader + 1];
		memcpy(text, "\x93NUMPY\x01\x00", 8);
		const int size = smartDetail::numpyHeader - 10;
		text[8] = (char)(size & 255); text[9] = (char)(size >> 8);
		memset(text + 10, ' ', size);
		const int length = snprintf(text + 10, size, "{'descr': '%s', 'fortran_order': False, 'shape': (%lld,%s), }", typeName.c_str(), steps, shape.c_str());
		text[10 + length] = ' ';
		text[smartDetail::numpyHeader - 1] = '\n';
		if (smartDetail::seekTo(file, 0) != 0 || fwrite(text, 1, smartDetail::numpyHeader, file) != (size_t)smartDetail::numpyHeader || smartDetail::seekTo(file, 0, SEEK_END) != 0)
			smartFail("writing %s failed: %s", path.c_str(), strerror(errno));
	}
	void work() // the thread
	{
		double lastHeader = smartDetail::seconds();
		std::unique_lock<std::mutex> hold(lock);
		while (true)
		{
			changed.wait(hold, [&] { return stopping || !full.empty(); });
			if (full.empty()) return;
			const int s = full.front();
			full.pop_front();
			const bool broken = !problem.empty();
			hold.unlock();
			std::string wrong;
			try
			{
				if (device >= 0) smartDetail::useDevice(device);
				if (slots[s].sent) slots[s].arrived->wait();
				if (!broken)
				{
					if (fwrite(slots[s].onCpu, 1, bytes, file) != bytes) smartFail("writing %s failed: %s", path.c_str(), strerror(errno));
					if (smartDetail::seconds() - lastHeader > 1) // so that the file can be read if the program stops
					{
						writeHeader(written + 1);
						if (fflush(file) != 0) smartFail("writing %s failed: %s", path.c_str(), strerror(errno));
						lastHeader = smartDetail::seconds();
					}
				}
			}
			catch (const std::exception &e) { wrong = e.what(); }
			hold.lock();
			if (!wrong.empty() && problem.empty()) problem = wrong;
			if (!broken && wrong.empty()) written++;
			free.push_back(s);
			changed.notify_all();
		}
	}
	void begin(int slotLocation)
	{
		file = fopen(path.c_str(), "wb");
		if (file == NULL) smartFail("cannot write %s: %s", path.c_str(), strerror(errno));
		writeHeader(0);
		for (size_t s = 0; s < slots.size(); s++)
		{
			if (slotLocation == smartDevice)
			{
				slots[s].between = smartDetail::allocate(bytes, smartDevice);
				slots[s].copied.reset(new smartDetail::Mark(true));
				slots[s].arrived.reset(new smartDetail::Mark(true));
			}
			slots[s].onCpu = smartDetail::allocate(bytes, slotLocation == smartDevice ? smartPinnedHost : smartHost);
			free.push_back((int)s);
		}
		writer = std::thread([this] { work(); });
	}
	void releaseSlots()
	{
		for (Slot &s : slots)
		{
			if (s.between != NULL) smartDetail::release(s.between, smartDevice);
			if (s.onCpu != NULL) smartDetail::release(s.onCpu, device >= 0 ? smartPinnedHost : smartHost);
			s = Slot();
		}
	}
	template <typename T> bool put(const T *data, int where, int gpu, const smartSize *shapeNow, bool single)
	{
		typedef smartDetail::NumpyType<T> Type;
		if (ended) smartFail("%s is finished. make another smartRecorder", path.c_str());
		const bool onGpu = where == smartDevice;
		if (file == NULL)
		{
			for (int k = 0; k < 4; k++) n[k] = shapeNow[k];
			if (n[0] * n[1] * n[2] * n[3] < 1) smartFail("there is no data to record");
			typeName = Type::name();
			bytes = (size_t)(n[0] * n[1] * n[2] * n[3]) * sizeof(T);
			int last = 3;
			while (last > 0 && n[last] == 1) last--;
			if (!single) for (int k = last; k >= 0; k--) shape += " " + std::to_string(n[k]) + ","; // x is the last one in numpy
			if (Type::lanes > 1) shape += " " + std::to_string(Type::lanes) + ",";
			device = onGpu ? gpu : -1;
			elementSize = sizeof(T);
			try { begin(where); }
			catch (...) { ended = true; releaseSlots(); if (file != NULL) fclose(file); file = NULL; throw; }
		}
		if (memcmp(n, shapeNow, sizeof(n)) != 0) smartFail("%s has steps of %lld x %lld x %lld x %lld, not %lld x %lld x %lld x %lld", path.c_str(),
			(long long)n[0], (long long)n[1], (long long)n[2], (long long)n[3], (long long)shapeNow[0], (long long)shapeNow[1], (long long)shapeNow[2], (long long)shapeNow[3]);
		if (typeName != Type::name() || elementSize != sizeof(T)) smartFail("%s has another type of numbers (%s)", path.c_str(), typeName.c_str());
		if (device != (onGpu ? gpu : -1)) smartFail("all steps of %s must come from the same GPU, or from the CPU", path.c_str());

		int s;
		{
			std::unique_lock<std::mutex> hold(lock);
			if (!problem.empty()) smartFail("%s", problem.c_str());
			asked++;
			if (free.empty() && whenFull == smartSkipIfFull) { left++; return false; }
			changed.wait(hold, [&] { return !free.empty(); });
			if (!problem.empty()) smartFail("%s", problem.c_str());
			s = free.front();
			free.pop_front();
		}
		try
		{
			slots[s].sent = onGpu;
			if (onGpu) smartDetail::sendToCpu(slots[s].onCpu, slots[s].between, data, bytes, *slots[s].copied, *slots[s].arrived);
			else memcpy(slots[s].onCpu, data, bytes);
		}
		catch (...) { std::lock_guard<std::mutex> hold(lock); free.push_back(s); throw; }
		{ std::lock_guard<std::mutex> hold(lock); full.push_back(s); }
		changed.notify_all();
		return true;
	}
	size_t elementSize = 0;

public:
	// queue: how many arrays can be on their way. each needs its size on the GPU and on the CPU
	explicit smartRecorder(const std::string &_path, smartWhenFull _whenFull = smartWaitIfFull, int queue = 4) : path(_path), whenFull(_whenFull)
	{
		if (queue < 1 || queue > 10000) smartFail("the queue of a recorder has 1 to 10000 places, not %d", queue);
		slots.resize((size_t)queue);
	}
	smartRecorder(const smartRecorder &) = delete;
	smartRecorder &operator=(const smartRecorder &) = delete;
	~smartRecorder() { try { finish(); } catch (const std::exception &e) { fprintf(stderr, "%s\n", e.what()); } }

	// the next step. the array can be changed right after it. false: it was skipped, because the queue is full
	template <typename T, int location> bool add(const smartMemory<T, location> &a)
	{
		const smartSize shapeNow[4] = {a.sizeX(), a.sizeY(), a.sizeZ(), a.sizeW()};
		typedef typename std::remove_const<T>::type Element;
		if constexpr (location == smartDevice)
		{
			smartOnDevice on(a.device());
			return put<Element>(a.data(), location, a.device(), shapeNow, false);
		}
		else
		{
			smartDetail::beforeReading<location>();
			return put<Element>(a.data(), smartHost, 0, shapeNow, false);
		}
	}
	// one number for each step, such as the time
	template <typename T, typename = typename std::enable_if<std::is_arithmetic<T>::value>::type> bool add(T number)
	{
		const smartSize one[4] = {1, 1, 1, 1};
		return put<T>(&number, smartHost, 0, one, true);
	}
	// waits until all is on the disk, and throws if something went wrong
	void finish()
	{
		if (ended) return;
		ended = true;
		if (file == NULL) return;
		{ std::lock_guard<std::mutex> hold(lock); stopping = true; }
		changed.notify_all();
		writer.join();
		releaseSlots();
		try { writeHeader(written); } catch (const std::exception &e) { if (problem.empty()) problem = e.what(); }
		if (fclose(file) != 0 && problem.empty()) problem = "writing " + path + " failed: " + strerror(errno);
		file = NULL;
		if (!problem.empty()) smartFail("%s", problem.c_str());
	}
	long long size() { std::lock_guard<std::mutex> hold(lock); return asked - left; } // steps that are saved, or on their way
	long long skipped() { std::lock_guard<std::mutex> hold(lock); return left; }
};

// reads a file of smartRecorder, or one from np.save, whose first direction are the steps
template <typename T>
class smartRecording
{
	std::string path;
	FILE *file = NULL;
	long long start = 0, steps = 0;
	smartSize n[4] = {1, 1, 1, 1};
	smartMemory<T> seen;
	smartMemory<T, smartPinnedHost> read;

	void parse()
	{
		typedef smartDetail::NumpyType<T> Type;
		unsigned char first[12];
		if (fread(first, 1, 10, file) != 10 || memcmp(first, "\x93NUMPY", 6) != 0) smartFail("%s is not a .npy file", path.c_str());
		size_t length = first[8] + 256 * (size_t)first[9];
		start = 10;
		if (first[6] > 1)
		{
			if (fread(first + 10, 1, 2, file) != 2) smartFail("%s is not complete", path.c_str());
			length += ((size_t)first[10] << 16) + ((size_t)first[11] << 24);
			start = 12;
		}
		if (length > 1000000) smartFail("%s is not a .npy file", path.c_str());
		std::string text(length, ' ');
		if (fread(&text[0], 1, length, file) != length) smartFail("%s is not complete", path.c_str());
		start += (long long)length;
		auto after = [&](const char *key) { const size_t at = text.find(key); const size_t colon = at == std::string::npos ? at : text.find(':', at); if (colon == std::string::npos) smartFail("%s has no %s", path.c_str(), key); return colon + 1; };
		size_t at = text.find('\'', after("'descr'"));
		const size_t end = at == std::string::npos ? at : text.find('\'', at + 1);
		if (end == std::string::npos) smartFail("%s has a type that cannot be read here", path.c_str());
		const std::string found = text.substr(at + 1, end - at - 1);
		if (found != Type::name()) smartFail("%s has numbers of the type %s, not %s", path.c_str(), found.c_str(), Type::name().c_str());
		at = text.find_first_not_of(' ', after("'fortran_order'"));
		if (at != std::string::npos && text.compare(at, 4, "True") == 0) smartFail("%s has its columns first. save it with np.save(name, np.ascontiguousarray(a))", path.c_str());
		at = text.find('(', after("'shape'"));
		std::vector<long long> shape;
		const char *c = at == std::string::npos ? "" : text.c_str() + at + 1;
		while (*c != 0 && *c != ')')
		{
			char *next;
			const long long v = strtoll(c, &next, 10);
			if (next == c) { c++; continue; }
			if (v < 0) smartFail("%s has a shape that cannot be read here", path.c_str());
			shape.push_back(v);
			c = next;
		}
		if (Type::lanes > 1)
		{
			if (shape.size() < 2 || shape.back() != Type::lanes) smartFail("%s needs %d numbers in its last direction for this type", path.c_str(), Type::lanes);
			shape.pop_back();
		}
		if (shape.empty() || shape.size() > 5) smartFail("%s needs 1 to 5 directions, and the first are the steps", path.c_str());
		double size = 1;
		for (size_t k = 1; k < shape.size(); k++) { n[shape.size() - 1 - k] = shape[k]; size *= (double)shape[k]; }
		if (size < 1 || size * sizeof(T) > 1e15) smartFail("%s has steps of an impossible size", path.c_str());
		// if the program that made it was stopped, some of the data can be missing
		smartDetail::seekTo(file, 0, SEEK_END);
		const long long complete = (smartDetail::placeIn(file) - start) / (long long)(bytes());
		steps = shape[0] < complete ? shape[0] : complete;
	}
	size_t bytes() const { return (size_t)(n[0] * n[1] * n[2] * n[3]) * sizeof(T); }

public:
	explicit smartRecording(const std::string &_path) : path(_path)
	{
		file = fopen(path.c_str(), "rb");
		if (file == NULL) smartFail("cannot read %s: %s", path.c_str(), strerror(errno));
		try { parse(); } catch (...) { fclose(file); throw; }
	}
	smartRecording(const smartRecording &) = delete;
	smartRecording &operator=(const smartRecording &) = delete;
	~smartRecording() { if (file != NULL) fclose(file); }

	long long size() const { return steps; } // how many steps
	smartSize sizeX() const { return n[0]; }
	smartSize sizeY() const { return n[1]; }
	smartSize sizeZ() const { return n[2]; }
	smartSize sizeW() const { return n[3]; }

	// reads step k to the GPU. always into the same memory: a page that shows it follows, and what was there is gone.
	// it belongs to this object. to keep it: smartMemory<float> mine; mine = saved.step(k);
	smartMemory<T> step(long long k)
	{
		if (k < 0 || k >= steps) smartFail("%s has the steps 0 to %lld, not %lld", path.c_str(), steps - 1, k);
		if (read.size() == 0)
		{
			auto a = smartOwn<T>(n[0], n[1], n[2], n[3]);
			auto b = smartOwn<T, smartPinnedHost>(n[0], n[1], n[2], n[3]);
			swap(seen, a); swap(read, b);
		}
		if (smartDetail::seekTo(file, start + k * (long long)bytes()) != 0 || fread(read.data(), 1, bytes(), file) != bytes()) smartFail("reading step %lld of %s failed", k, path.c_str());
		seen = read;
		return seen.borrow();
	}
};

SMART_END
