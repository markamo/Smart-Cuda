/*
 *  SMART CUDA 0.3.5: your own functions, connected
 *
 *      smartCompute blur(smartView<float> in, smartView<float, smartWrite> out, int radius);
 *      smartCompute mix(smartView<float> a, smartView<float> b, smartView<float, smartWrite> out, float how);
 *
 *      smartPipeline<float> p;                 // a chain: each stage reads the one before
 *      p.add("blur", blur, 3);                 // a kernel, and its extra arguments
 *      p.add("edges", edges);
 *      p.add("rows", {1, 0}, addRows);         // the shape of its output. 0: the same as its input
 *      p.run(image);                           // returns the result, borrowed
 *
 *      auto soft = p.add("blur", blur, p.input(), 3); // branches: name the layers that a stage reads
 *      auto lines = p.add("edges", edges, p.input());
 *      p.add("mix", mix, soft, lines, 0.5f);          // and join: several inputs, then the output, then the rest
 *
 *      p.add("sum", smartOps::sum, soft, lines); // a function of single values, for every element
 *      auto both = p.stack("both", soft, lines);      // layers as planes of one array, and p.split() back
 *      p.resize("small", soft, {320, 240});
 *
 *      auto radius = p.knob("radius", 3, 0, 20);      // a number that you can turn while it runs
 *      p.add("blur", blur, radius);
 *      p.addVersion("blur", "median", median, radius); // another kernel for the same stage
 *      auto before = p.settings();                    // knobs, versions, and what is switched off
 *      radius = 8;
 *      p.chooseVersion("blur", "median");
 *      p.compare(before, "edges").largest;            // runs both on the same input
 *
 *      p.layer("blur");                        // the output of any stage
 *      p.save("snapshots");                    // every layer as a picture, and a table of their values
 *
 *  The pipeline owns the memory between the stages and uses it again for the next run.
 *  Stages run in the order in which they were added.
 */

#pragma once

#include "smartImage.hpp"
#include "smartOperators.hpp"
#include "smartTimer.hpp"
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

SMART_BEGIN

// the shape of the output of a stage: {128}, {640, 480}... up to 4 directions. 0: the same as its first input
struct smartLayerShape
{
	smartSize n[4];
	smartLayerShape(smartSize x, smartSize y = 1, smartSize z = 1, smartSize w = 1) : n{x, y, z, w} {}
};

// a layer of a pipeline, from p.input() or p.add(). give it to every stage that reads it
template <typename T>
struct smartLayer
{
	int index = -1;
	const void *owner = NULL;
};

namespace smartDetail
{
	struct Knob { std::string name; double value, start, low, high, step; bool (*fits)(double); bool whole; };
	struct AnyLayer;

	// can a knob of this type have this value? converting others is not defined. Real is the type of the value: long double
	// must not become double before this, because then -2^63 - 1 is -2^63
	template <typename T, typename Real = double> bool fitsKnob(Real value)
	{
		if constexpr (std::is_same<T, bool>::value) return true;
		else if constexpr (std::is_integral<T>::value) return std::trunc(value) >= (Real)std::numeric_limits<T>::lowest() && value < std::ldexp((Real)1, std::numeric_limits<T>::digits);
		else return !(value > std::numeric_limits<T>::max() || value < std::numeric_limits<T>::lowest()) || value == INFINITY || value == -INFINITY;
	}
	// a knob holds a double. whole numbers above 2^53 may not fit into it exactly: better an error than another number
	template <typename T> double knobValue(const char *name, T value)
	{
		const double v = (double)value;
		if constexpr (std::is_integral<T>::value && !std::is_same<T, bool>::value)
			if (!fitsKnob<T>(v) || (T)v != value) smartFail("%s cannot be %s: a knob holds whole numbers exactly up to 9007199254740992, and above only some of them", name, std::to_string(value).c_str());
		return v;
	}
	// the same for a number of another type: it is checked before it is converted
	template <typename T, typename V> T knobFrom(const char *name, V value)
	{
		if constexpr (std::is_same<T, bool>::value) return value != 0;
		else
		{
			bool fits;
			if constexpr (std::is_floating_point<V>::value) fits = fitsKnob<T>(value);
			else fits = fitsKnob<T>(knobValue(name, value));
			if (!fits) smartFail("%s cannot be %.20Lg: this is too large or too small for the type of the knob", name, (long double)value);
			return (T)value;
		}
	}
}

// a number that can change between two runs, from p.knob(). give it to a stage like a normal argument,
// or use it in a function as a number. a copy is the same knob
template <typename T>
class smartKnob
{
	std::shared_ptr<smartDetail::Knob> knob;
	template <typename U> friend class smartPipeline;
	explicit smartKnob(std::shared_ptr<smartDetail::Knob> k) : knob(std::move(k)) {}
public:
	smartKnob() {}
	T get() const { if (!knob) smartFail("this knob is empty. make it with p.knob()"); return (T)knob->value; }
	operator T() const { return get(); }
	template <typename V, typename = typename std::enable_if<std::is_arithmetic<V>::value && !std::is_same<V, T>::value>::type>
	smartKnob &operator=(V value) { (void)get(); return *this = smartDetail::knobFrom<T>(knob->name.c_str(), value); }
	template <typename U, typename = typename std::enable_if<!std::is_same<U, T>::value>::type>
	smartKnob &operator=(const smartKnob<U> &other) { return *this = other.get(); } // its value. from one of the same type: the same knob
	smartKnob &operator=(T value)
	{
		(void)get();
		const double v = smartDetail::knobValue(knob->name.c_str(), value);
		if (!(v >= knob->low && v <= knob->high)) smartFail("%s goes from %g to %g, not to %g", knob->name.c_str(), knob->low, knob->high, v);
		knob->value = v;
		return *this;
	}
};

// what can be changed in a pipeline between two runs: from p.settings(), and back with p.useSettings()
struct smartSettings
{
	struct Knob { std::string name; double value; };
	struct Stage { std::string name, version; bool on; };
	std::vector<Knob> knobs;
	std::vector<Stage> stages;
};

// how a layer changed, from p.compare()
struct smartChange
{
	double largest = 0, average = 0;           // the differences. infinite if only one of the two is NaN or infinite
	smartSize different = 0, count = 0;        // how many elements are not the same, of how many
	float millisecondsBefore = 0, millisecondsNow = 0;           // of this stage
	float allMillisecondsBefore = 0, allMillisecondsNow = 0;     // of the pipeline
	smartMemory<float> difference;             // for each element, for smartSave or a window
	std::shared_ptr<smartDetail::AnyLayer> before;
};

namespace smartDetail
{
	// an extra argument, kept until the stage runs. memory is borrowed: it must live as long as the pipeline
	template <typename A> A hold(const A &value) { return value; }
	template <typename T, int location> smartMemory<T, location> hold(const smartMemory<T, location> &memory) { return memory.borrow(); }
	// and its value when the stage runs
	template <typename A> const A &current(const A &value) { return value; }
	template <typename T> T current(const smartKnob<T> &knob) { return knob.get(); }
	// another GPU may still be using pinned or unified memory
	template <typename T, int location> const smartMemory<T, location> &current(const smartMemory<T, location> &memory) { beforeUsing<location>(); return memory; }
	template <typename T, smartAccess access, int location> const smartView<T, access, location> &current(const smartView<T, access, location> &view) { beforeUsing<location>(); return view; }

	template <typename T> struct TypeOf { static const char tag; }; // its address says which type a layer has
	template <typename T> const char TypeOf<T>::tag = 0;
	template <typename T> const char *nameOf()
	{
		if constexpr (std::is_same<T, float>::value) return "float";
		else if constexpr (std::is_same<T, double>::value) return "double";
		else if constexpr (std::is_same<T, int>::value) return "int";
		else if constexpr (std::is_same<T, unsigned char>::value) return "unsigned char";
		else if constexpr (std::is_same<T, uchar4>::value) return "uchar4";
		else if constexpr (std::is_same<T, float2>::value) return "float2";
		else if constexpr (std::is_same<T, float4>::value) return "float4";
		else if constexpr (std::is_integral<T>::value) return "other whole numbers";
		else return "another type";
	}

	template <typename T>
	smartCompute toFloatKernel(smartView<T> in, smartView<float, smartWrite> out)
	{
		const smartSize i = smartX();
		if (i < out.size()) out[i] = (float)in[i];
	}

	inline smartAnywhere double apart(uchar4 a, uchar4 b)
	{
		const double x = apart(a.x, b.x), y = apart(a.y, b.y), z = apart(a.z, b.z);
		return x > y ? (x > z ? x : z) : (y > z ? y : z);
	}
	template <typename T>
	smartCompute differenceKernel(smartView<T> before, smartView<T> now, smartView<float, smartWrite> difference, smartView<double, smartWrite> exact)
	{
		const smartSize i = smartX();
		if (i >= now.size()) return;
		double d;
		if constexpr (std::is_arithmetic<T>::value) d = apart(+before[i], +now[i]); // +: see scanGroup
		else d = apart(before[i], now[i]);
		difference[i] = (float)d; // only to look at: float has no 1e-60, and no 1e60
		exact[i] = d;
	}
	template <typename T>
	smartCompute markDifferent(smartView<T, smartWrite> exact)
	{
		const smartSize i = smartX();
		if (i < exact.size()) exact[i] = exact[i] == 0 ? 0 : 1; // NaN: 1
	}

	// a moment on one GPU
	struct Clock
	{
		std::unique_ptr<Mark> mark;
		int device = -1;
		void record()
		{
			if (device != smartCurrentDevice()) { mark.reset(new Mark()); device = smartCurrentDevice(); }
			mark->record();
		}
	};

	// a layer without its type
	struct AnyLayer
	{
		const void *type;
		const char *typeName;
		bool isNumber, isPicture;
		bool shared = false; // an input in unified memory: another GPU may write to it before each run
		virtual ~AnyLayer() {}
		virtual void make(const smartSize *n) = 0;          // memory on the current GPU, if there is none that fits
		virtual void shape(smartSize *n) const = 0;
		virtual int device() const = 0;
		virtual AnyLayer &on(int device, long long run, const Clock &ready) = 0; // a copy on another GPU, made once for each run
		virtual bool overlaps(const char *from, const char *to) const = 0;
		virtual smartStats measure() const = 0;
		virtual smartMemory<float> numbers() const = 0;     // to look at
		virtual smartMemory<uchar4> picture() const = 0;
		virtual std::shared_ptr<AnyLayer> copy() const = 0;
		virtual void compare(const AnyLayer &before, smartChange &change) const = 0;
		bool empty() const { smartSize n[4]; shape(n); return n[0] * n[1] * n[2] * n[3] == 0; }
	};

	template <typename T>
	struct LayerOf : AnyLayer
	{
		smartMemory<T> memory;
		smartMemory<T> copied; // for input that has to be copied, for example from the CPU
		std::vector<std::unique_ptr<LayerOf<T>>> elsewhere;
		long long madeInRun = -1;
		Clock arrived;

		LayerOf()
		{
			type = &TypeOf<T>::tag;
			typeName = nameOf<T>();
			isNumber = std::is_arithmetic<T>::value;
			isPicture = std::is_same<T, uchar4>::value;
		}
		void make(const smartSize *n) override
		{
			if (memory.owns() && memory.sizeX() == n[0] && memory.sizeY() == n[1] && memory.sizeZ() == n[2] && memory.sizeW() == n[3] && memory.device() == smartCurrentDevice()) return;
			{ smartMemory<T> old; swap(memory, old); } // first free, then ask for more
			auto fresh = smartOwn<T>(n[0], n[1], n[2], n[3]);
			swap(memory, fresh);
		}
		void shape(smartSize *n) const override { n[0] = memory.sizeX(); n[1] = memory.sizeY(); n[2] = memory.sizeZ(); n[3] = memory.sizeW(); }
		int device() const override { return memory.device(); }
		AnyLayer &on(int device, long long run, const Clock &ready) override
		{
			if (device == memory.device()) return *this;
			if ((int)elsewhere.size() <= device) elsewhere.resize(device + 1);
			if (!elsewhere[device]) elsewhere[device].reset(new LayerOf<T>());
			LayerOf<T> &there = *elsewhere[device];
			if (there.madeInRun != run || there.empty())
			{
				smartOnDevice on(device);
				smartSize n[4];
				shape(n);
				there.make(n);
				there.arrived.record();     // makes the mark, on that GPU
				copyFromDevice(there.memory.data(), memory.data(), memory.device(), memory.size() * sizeof(T), *ready.mark, *there.arrived.mark); // waits only for this layer
				there.madeInRun = run;
				smartOnDevice back(memory.device());
				there.arrived.mark->hold(); // nothing may change the layer before it is copied
			}
			return there;
		}
		bool overlaps(const char *from, const char *to) const override
		{
			auto touches = [&](const smartMemory<T> &m) { return m.data() != NULL && from < (const char *)(m.data() + m.size()) && (const char *)m.data() < to; };
			if (touches(copied) || (memory.owns() && touches(memory))) return true;
			for (const auto &there : elsewhere) if (there && there->overlaps(from, to)) return true;
			return false;
		}
		smartStats measure() const override
		{
			if constexpr (std::is_arithmetic<T>::value) return smartMeasure(memory);
			else { smartStats none; none.clear(); return none; }
		}
		smartMemory<float> numbers() const override
		{
			if constexpr (std::is_same<T, float>::value) return memory.borrow();
			else if constexpr (std::is_arithmetic<T>::value)
			{
				smartOnDevice on(memory.device());
				auto result = smartOwn<float>(memory.sizeX(), memory.sizeY(), memory.sizeZ(), memory.sizeW());
				smartLaunch(toFloatKernel<T>, memory.size(), memory, result);
				return result;
			}
			else smartFail("a layer of %s has no numbers to show", typeName);
		}
		smartMemory<uchar4> picture() const override
		{
			if constexpr (std::is_same<T, uchar4>::value) return memory.borrow();
			else smartFail("a layer of %s is not a picture", typeName);
		}
		std::shared_ptr<AnyLayer> copy() const override
		{
			std::shared_ptr<LayerOf<T>> result(new LayerOf<T>());
			smartOnDevice on(memory.device());
			auto fresh = memory.copy();
			swap(result->memory, fresh);
			return result;
		}
		void compare(const AnyLayer &other, smartChange &change) const override
		{
			if constexpr (std::is_arithmetic<T>::value || std::is_same<T, uchar4>::value)
			{
				const smartMemory<T> &old = static_cast<const LayerOf<T> &>(other).memory;
				if (old.sizeX() != memory.sizeX() || old.sizeY() != memory.sizeY() || old.sizeZ() != memory.sizeZ() || old.sizeW() != memory.sizeW()) smartFail("the two versions have different shapes");
				smartOnDevice on(memory.device());
				smartMemory<T> here;
				if (old.device() != memory.device()) here = old; // a stage that was off can show a layer of another GPU
				change.difference = smartOwn<float>(memory.sizeX(), memory.sizeY(), memory.sizeZ(), memory.sizeW());
				auto exact = smartOwn<double>(memory.size());
				smartLaunch(differenceKernel<T>, memory.size(), here.size() > 0 ? here : old, memory, change.difference, exact);
				const smartStats s = smartMeasure(exact);
				smartLaunch(markDifferent<double>, exact.size(), exact);
				change.count = memory.size();
				change.different = (smartSize)(smartMeasure(exact).sum + 0.5);
				change.largest = s.bad > 0 ? INFINITY : s.high;
				change.average = s.bad > 0 ? INFINITY : s.mean;
			}
			else smartFail("layers of %s cannot be compared", typeName);
		}
	};

	struct Step
	{
		virtual ~Step() {}
		virtual void run(AnyLayer *const *in, AnyLayer &out) = 0;
		virtual void shape(AnyLayer *const *in, smartSize *n) const { in[0]->shape(n); } // of its output, if add() was not given one
		virtual bool share(AnyLayer *const *, AnyLayer &) { return false; }              // true: the output is a part of an input, so there is nothing to run
	};
	template <typename T> smartMemory<T> &memoryOf(AnyLayer &layer) { return static_cast<LayerOf<T> &>(layer).memory; }

	template <typename In, typename Out, typename Kernel, typename Held> struct KernelStep;
	template <typename... In, typename Out, typename Kernel, typename... Held>
	struct KernelStep<std::tuple<In...>, Out, Kernel, std::tuple<Held...>> : Step
	{
		Kernel kernel;
		std::tuple<Held...> held;
		KernelStep(Kernel k, std::tuple<Held...> &&h) : kernel(k), held(std::move(h)) {}
		void run(AnyLayer *const *in, AnyLayer &out) override { call(in, memoryOf<Out>(out), std::index_sequence_for<In...>(), std::index_sequence_for<Held...>()); }
		template <size_t... i, size_t... h>
		void call(AnyLayer *const *in, const smartMemory<Out> &out, std::index_sequence<i...>, std::index_sequence<h...>)
		{
			launch(out.shape(), memoryOf<In>(*in[i])..., out, current(std::get<h>(held))...);
		}
		template <typename... A> void launch(smartShape shape, const A &...arguments) { smartLaunch(kernel, shape, arguments...); }
	};

	template <typename In, typename Out, typename Function> struct FunctionStep;
	template <typename... In, typename Out, typename Function>
	struct FunctionStep<std::tuple<In...>, Out, Function> : Step
	{
		Function function;
		explicit FunctionStep(Function f) : function(std::move(f)) {}
		void run(AnyLayer *const *in, AnyLayer &out) override { call(in, memoryOf<Out>(out), std::index_sequence_for<In...>()); }
		template <size_t... i>
		void call(AnyLayer *const *in, smartMemory<Out> &out, std::index_sequence<i...>) { function(static_cast<const smartMemory<In> &>(memoryOf<In>(*in[i]))..., out); }
	};

	// a function of single values, for each element of its layers
	template <typename In, typename Out, typename Function, typename Held> struct ElementStep;
	template <typename... In, typename Out, typename Function, typename... Held>
	struct ElementStep<std::tuple<In...>, Out, Function, std::tuple<Held...>> : Step
	{
		Function function;
		std::tuple<Held...> held;
		ElementStep(const Function &f, std::tuple<Held...> &&h) : function(f), held(std::move(h)) {}
		void shape(AnyLayer *const *in, smartSize *n) const override
		{
			int from = -1; // the first layer with more than one element
			for (int i = 0; i < (int)sizeof...(In); i++)
			{
				smartSize m[4];
				in[i]->shape(m);
				if (m[0] * m[1] * m[2] * m[3] == 1) continue;
				if (from < 0) { from = i; for (int d = 0; d < 4; d++) n[d] = m[d]; }
				else for (int d = 0; d < 4; d++) if (m[d] != n[d])
					smartFail("layer %d that it reads is %lld x %lld x %lld x %lld, but layer %d is %lld x %lld x %lld x %lld. p.resize() makes them the same size", i + 1, m[0], m[1], m[2], m[3], from + 1, n[0], n[1], n[2], n[3]);
			}
			if (from < 0) in[0]->shape(n);
		}
		void run(AnyLayer *const *in, AnyLayer &out) override { call(in, memoryOf<Out>(out), std::index_sequence_for<In...>(), std::index_sequence_for<Held...>()); }
		template <size_t... i, size_t... h>
		void call(AnyLayer *const *in, const smartMemory<Out> &out, std::index_sequence<i...>, std::index_sequence<h...>)
		{
			typedef Bound<Function, typename std::decay<decltype(current(std::get<h>(held)))>::type...> What;
			launch(elementsKernel<Out, What, In...>, out.size(), out, What(function, current(std::get<h>(held))...), memoryOf<In>(*in[i])...);
		}
		template <typename Kernel, typename... A> void launch(Kernel kernel, smartSize count, const A &...arguments) { smartLaunch(kernel, count, arguments...); }
	};
	// layers of the same shape as rows, planes or volumes of one array
	template <typename T> struct StackStep : Step
	{
		int count;
		explicit StackStep(int c) : count(c) {}
		void shape(AnyLayer *const *in, smartSize *n) const override
		{
			in[0]->shape(n);
			for (int i = 1; i < count; i++)
			{
				smartSize m[4];
				in[i]->shape(m);
				for (int d = 0; d < 4; d++) if (m[d] != n[d])
					smartFail("layer %d that it reads is %lld x %lld x %lld x %lld, but the first is %lld x %lld x %lld x %lld. p.resize() makes them the same size", i + 1, m[0], m[1], m[2], m[3], n[0], n[1], n[2], n[3]);
			}
			if (n[3] > 1) smartFail("4D layers cannot be stacked, because there is no fifth direction");
			n[n[2] > 1 ? 3 : n[1] > 1 ? 2 : 1] = count;
		}
		void run(AnyLayer *const *in, AnyLayer &out) override
		{
			smartMemory<T> &all = memoryOf<T>(out);
			for (int i = 0; i < count; i++) all.slice(i, 1) = memoryOf<T>(*in[i]);
		}
	};
	// layers next to each other in one direction, 0 for x to 3 for w. only there, their sizes can be different
	template <typename T> struct JoinStep : Step
	{
		int count, direction;
		JoinStep(int c, int d) : count(c), direction(d) {}
		void shape(AnyLayer *const *in, smartSize *n) const override
		{
			in[0]->shape(n);
			for (int i = 1; i < count; i++)
			{
				smartSize m[4];
				in[i]->shape(m);
				for (int d = 0; d < 4; d++) if (d != direction && m[d] != n[d])
					smartFail("layer %d that it reads has size%c() %lld, but the first has %lld. only size%c() can be different", i + 1, "XYZW"[d], m[d], n[d], "XYZW"[direction]);
				n[direction] += m[direction];
			}
		}
		void run(AnyLayer *const *in, AnyLayer &out) override
		{
			const smartMemory<T> &all = memoryOf<T>(out);
			smartSize start = 0;
			for (int i = 0; i < count; i++)
			{
				const smartMemory<T> &layer = memoryOf<T>(*in[i]);
				const smartSize n[4] = {layer.sizeX(), layer.sizeY(), layer.sizeZ(), layer.sizeW()};
				smartLaunch(placeKernel<T>, layer.size(), layer, all, direction, start);
				start += n[direction];
			}
		}
	};
	template <typename T> struct MultiplyStep : Step
	{
		static bool isVector(const smartSize *a, const smartSize *b) { return a[0] != b[1] && b[1] == 1 && a[0] == b[0] && b[2] == 1 && b[3] == 1; }
		void shape(AnyLayer *const *in, smartSize *n) const override
		{
			smartSize a[4], b[4];
			in[0]->shape(a);
			in[1]->shape(b);
			if (isVector(a, b)) { n[0] = a[1]; n[1] = 1; n[2] = a[2]; n[3] = a[3]; return; }
			if (a[0] != b[1]) smartFail("the first matrix has %lld columns, and the second %lld rows. they must be the same", a[0], b[1]);
			for (int d = 2; d < 4; d++) if (a[d] != b[d] && a[d] != 1 && b[d] != 1) smartFail("%lld matrices times %lld matrices. give as many of both, or a single one", a[d], b[d]);
			n[0] = b[0]; n[1] = a[1];
			for (int d = 2; d < 4; d++) n[d] = a[d] == 1 ? b[d] : a[d];
		}
		void run(AnyLayer *const *in, AnyLayer &out) override
		{
			smartSize a[4], b[4];
			in[0]->shape(a);
			in[1]->shape(b);
			const smartMemory<T> &to = memoryOf<T>(out);
			smartLaunch(multiplyKernel<T>, to.size(), memoryOf<T>(*in[0]), memoryOf<T>(*in[1]), to, isVector(a, b));
		}
	};
	template <typename T> struct TransposeStep : Step
	{
		void shape(AnyLayer *const *in, smartSize *n) const override { in[0]->shape(n); std::swap(n[0], n[1]); }
		void run(AnyLayer *const *in, AnyLayer &out) override { const smartMemory<T> &to = memoryOf<T>(out); smartLaunch(transposeKernel<T>, to.size(), memoryOf<T>(*in[0]), to); }
	};
	template <typename T, typename Out> struct DotStep : Step
	{
		typedef typename std::conditional<std::is_integral<T>::value, long long, double>::type Sum;
		smartMemory<Sum> many, few; // kept for the next run
		void shape(AnyLayer *const *in, smartSize *n) const override
		{
			smartSize a[4], b[4];
			in[0]->shape(a);
			in[1]->shape(b);
			if (a[0] * a[1] * a[2] * a[3] != b[0] * b[1] * b[2] * b[3]) smartFail("the layers have %lld and %lld elements. they must have the same number", a[0] * a[1] * a[2] * a[3], b[0] * b[1] * b[2] * b[3]);
			for (int d = 0; d < 4; d++) n[d] = 1;
		}
		void run(AnyLayer *const *in, AnyLayer &out) override
		{
			const smartMemory<T> &a = memoryOf<T>(*in[0]), &b = memoryOf<T>(*in[1]);
			fit(many, 16384);
			fit(few, 128);
			void (*first)(smartView<T>, smartView<T>, smartView<Sum, smartWrite>) = dotKernel<T, Sum>;
			void (*second)(smartView<Sum>, smartView<Sum, smartWrite>) = addUpKernel<Sum, Sum>;
			void (*third)(smartView<Sum>, smartView<Out, smartWrite>) = addUpKernel<Sum, Out>;
			smartLaunch(first, many.size(), a, b, many);
			smartLaunch(second, few.size(), many, few);
			smartLaunch(third, 1, few, memoryOf<Out>(out));
		}
		static void fit(smartMemory<Sum> &m, smartSize n)
		{
			if (m.size() == n && m.device() == smartCurrentDevice()) return;
			auto fresh = smartOwn<Sum>(n);
			swap(m, fresh);
		}
	};
	// a part of a layer, without copying it
	template <typename T> struct PartStep : Step
	{
		std::function<smartSize()> start, count; // elements, rows, planes or volumes
		int part = 0, parts = 0;                 // or one of so many equal parts
		void shape(AnyLayer *const *in, smartSize *n) const override { const auto piece = slice(in); n[0] = piece.sizeX(); n[1] = piece.sizeY(); n[2] = piece.sizeZ(); n[3] = piece.sizeW(); }
		bool share(AnyLayer *const *in, AnyLayer &out) override { auto piece = slice(in); swap(memoryOf<T>(out), piece); return true; }
		void run(AnyLayer *const *, AnyLayer &) override {}
		smartMemory<T> slice(AnyLayer *const *in) const
		{
			const smartMemory<T> &all = memoryOf<T>(*in[0]);
			if (parts == 0) return all.slice(start(), count());
			const smartSize n = all.sizeW() > 1 ? all.sizeW() : all.sizeZ() > 1 ? all.sizeZ() : all.sizeY() > 1 ? all.sizeY() : all.sizeX();
			if (n % parts != 0) smartFail("%lld rows, planes or volumes cannot be split into %d equal parts", n, parts);
			return all.slice(part * (n / parts), n / parts);
		}
	};
	template <typename T> struct ResizeStep : Step
	{
		bool nearest, like; // like: the shape of the second layer
		ResizeStep(bool _nearest, bool _like) : nearest(_nearest), like(_like) {}
		void shape(AnyLayer *const *in, smartSize *n) const override { in[like ? 1 : 0]->shape(n); }
		void run(AnyLayer *const *in, AnyLayer &out) override { const smartMemory<T> &to = memoryOf<T>(out); smartLaunch(resizeKernel<T>, to.size(), memoryOf<T>(*in[0]), to, nearest); }
	};

	// can the function be called with one value from each layer, and the numbers after them?
	template <typename Function, typename Values, typename Numbers> struct TakesElements;
	template <typename Function, typename... V, typename... N> struct TakesElements<Function, std::tuple<V...>, std::tuple<N...>> : std::is_invocable<const Function &, const V &..., const N &...> {};
	template <typename Function, typename Values, typename Numbers> struct ResultOf;
	template <typename Function, typename... V, typename... N> struct ResultOf<Function, std::tuple<V...>, std::tuple<N...>>
	{
		typedef typename std::decay<typename std::invoke_result<const Function &, const V &..., const N &...>::type>::type Result;
		typedef typename std::conditional<std::is_same<Result, bool>::value, int, Result>::type type;
		static constexpr size_t bytes = sizeof(smartView<float>) * (sizeof...(V) + 1) + sizeof(Bound<Function, N...>);
	};

	// what do the parameters of a kernel or a function hold?
	template <typename P> struct ViewOf { typedef void type; };
	template <typename T> struct ViewOf<smartView<T>> { typedef const T type; };
	template <typename T> struct ViewOf<smartView<T, smartWrite>> { typedef T type; };
	template <typename P> struct ElementOf { typedef void type; };
	template <typename T> struct ElementOf<smartMemory<T, smartDevice>> { typedef T type; };

	template <typename A> struct IsLayer : std::false_type {};
	template <typename T> struct IsLayer<smartLayer<T>> : std::true_type {};
	template <typename... A> constexpr int countLayers() // at the start of the arguments
	{
		int count = 0;
		bool more = true;
		((more = more && IsLayer<A>::value, count += more), ...);
		return count;
	}
	template <typename... A> constexpr bool layersFirst() { return countLayers<A...>() == (0 + ... + (int)IsLayer<A>::value); }

	template <typename F> struct Parameters;
	template <typename R, typename C, typename... A> struct Parameters<R (C::*)(A...) const> { typedef std::tuple<typename std::decay<A>::type...> type; };
	template <typename R, typename C, typename... A> struct Parameters<R (C::*)(A...)> { typedef std::tuple<typename std::decay<A>::type...> type; };
	template <typename R, typename C, typename... A> struct Parameters<R (C::*)(A...) const noexcept> { typedef std::tuple<typename std::decay<A>::type...> type; };
	template <typename R, typename C, typename... A> struct Parameters<R (C::*)(A...) noexcept> { typedef std::tuple<typename std::decay<A>::type...> type; };
	template <typename F, typename = void> struct Signature { static const bool known = false; }; // with auto parameters
	template <typename F> struct Signature<F, std::void_t<decltype(&F::operator())>> : Parameters<decltype(&F::operator())> { static const bool known = true; };

	// a small version of a picture or of numbers, in one part of a larger picture
	template <typename T>
	smartCompute thumbnailKernel(smartView<T> data, smartView<uchar4, smartWrite> picture, smartSize x0, smartSize y0, smartSize w, smartSize h, Range range, smartColors colors)
	{
		const smartSize i = smartX(), j = smartY();
		if (i >= w || j >= h) return;
		// the elements under this pixel, at most 8 x 8 of them
		const smartSize left = i * data.sizeX() / w, top = j * data.sizeY() / h;
		smartSize right = (i + 1) * data.sizeX() / w, bottom = (j + 1) * data.sizeY() / h;
		if (right <= left) right = left + 1;
		if (bottom <= top) bottom = top + 1;
		const smartSize stepX = (right - left + 7) / 8, stepY = (bottom - top + 7) / 8;
		if constexpr (std::is_same<T, uchar4>::value) // the average
		{
			int sum[3] = {0, 0, 0}, count = 0;
			for (smartSize y = top; y < bottom; y += stepY)
				for (smartSize x = left; x < right; x += stepX) { const uchar4 v = data(x, y); sum[0] += v.x; sum[1] += v.y; sum[2] += v.z; count++; }
			picture(x0 + i, y0 + j) = make_uchar4((unsigned char)(sum[0] / count), (unsigned char)(sum[1] / count), (unsigned char)(sum[2] / count), 255);
		}
		else // the largest, so that thin lines do not get lost
		{
			T largest = data(left, top);
			for (smartSize y = top; y < bottom; y += stepY) for (smartSize x = left; x < right; x += stepX) if (data(x, y) > largest) largest = data(x, y);
			picture(x0 + i, y0 + j) = colorOf(scaled(largest, range), colors);
		}
	}

	// all layers of a pipeline in one picture: where is each?
	struct Overview
	{
		enum { TITLE = 26, GAP = 8 };
		int columns = 1, w = 0, h = 0; // of one place
		Overview(int count, int width, int height, double shape)
		{
			double best = 0;
			for (int c = 1; c <= count; c++) // the number of columns with the largest pictures
			{
				const double x = width / c - GAP, y = height / ((count + c - 1) / c) - TITLE - GAP;
				const double size = x < y * shape ? x : y * shape;
				if (size > best) { best = size; columns = c; }
			}
			w = width / columns;
			h = height / ((count + columns - 1) / columns);
		}
		int x(int i) const { return i % columns * w + GAP / 2; }
		int y(int i) const { return i / columns * h; }
	};
}

template <typename T = float>
class smartPipeline
{
	struct Version { std::string name; std::shared_ptr<smartDetail::Step> step; std::vector<int> reads; };
	struct Node // an input, or a stage and its output
	{
		char name[64];
		std::vector<Version> versions;           // step and reads are those of the chosen one
		int version = 0;
		std::shared_ptr<smartDetail::Step> step; // none: an input
		std::unique_ptr<smartDetail::AnyLayer> layer;
		std::vector<int> reads;
		bool enabled = true;
		bool resizes = false;                    // has a shape of its own
		smartLayerShape shape = smartLayerShape(0, 0, 0, 0);
		int device = -1;                         // -1: that of the pipeline
		bool sync = false;                       // wait for everything before it?
		smartDetail::Clock begin, end;           // for an input, begin is the start of the run
		int after = -1;                          // whose end is the begin of this one. -1: it has its own
		bool timed = false;
	};
	std::vector<Node> nodes; // 0 is the first input
	int last = 0;            // the last stage
	int device = -1;         // -1: where the first input is
	std::vector<smartDetail::AnyLayer *> inputs; // of the stage that runs
	bool syncNext = false, ran = false;
	long long runs = 0;
	int into = -1;           // the stage that gets another version, while it is added
	std::vector<std::shared_ptr<smartDetail::Knob>> allKnobs;

	void checkName(const char *name) const
	{
		if (strlen(name) >= sizeof(Node::name)) smartFail("the name of a layer can have 63 bytes at most, and this one has %d: %s", (int)strlen(name), name);
		for (const Node &node : nodes) if (strcmp(node.name, name) == 0) smartFail("this pipeline already has a layer called %s", name);
	}
	template <typename U>
	Node &addNode(const char *name)
	{
		checkName(name);
		if (strlen(name) > 50) fprintf(stderr, "Smart CUDA: warning: the name of this layer has %d bytes. more than 63 are an error: %s\n", (int)strlen(name), name);
		Node node;
		snprintf(node.name, sizeof(node.name), "%s", name);
		node.layer.reset(new smartDetail::LayerOf<U>());
		nodes.push_back(std::move(node));
		ran = false;
		return nodes.back();
	}
	int find(const char *name) const
	{
		for (size_t i = 0; i < nodes.size(); i++) if (strcmp(nodes[i].name, name) == 0) return (int)i;
		smartFail("this pipeline has no stage called %s", name);
	}
	int findStage(const char *name) const
	{
		const int i = find(name);
		if (!nodes[i].step) smartFail("%s is an input, not a stage", name);
		return i;
	}
	void checkLayer(int i) const
	{
		if (i < 0 || i >= (int)nodes.size()) smartFail("this pipeline has layers 0 to %d, not %d", size(), i);
		if (!ran) smartFail("run the pipeline first");
	}
	template <typename U> int indexOf(const smartLayer<U> &layer) const
	{
		if (layer.owner != this || layer.index < 0 || layer.index >= (int)nodes.size()) smartFail("this layer belongs to another pipeline");
		return layer.index;
	}
	int source(int i) const { while (!nodes[i].enabled) i = nodes[i].reads[0]; return i; } // a stage that is off passes its first input on
	template <typename U> smartDetail::LayerOf<U> &holder(int i) const
	{
		if (nodes[i].layer->type != &smartDetail::TypeOf<U>::tag)
			smartFail("the layer %s holds %s, not %s. write p.layer<type>(name), or use what add() returned", nodes[i].name, nodes[i].layer->typeName, smartDetail::nameOf<U>());
		return static_cast<smartDetail::LayerOf<U> &>(*nodes[i].layer);
	}

	// connects a new stage. types are the types that it reads
	template <typename... In, typename Out>
	smartLayer<Out> connect(const char *name, const smartLayerShape *shape, std::tuple<In...>, smartLayer<Out>, std::vector<int> reads, std::unique_ptr<smartDetail::Step> step)
	{
		if (shape) for (smartSize n : shape->n) if (n < 0) smartFail("stage %s: sizes cannot be negative", name);
		if (reads.empty() && into >= 0) reads = nodes[into].reads;
		if (reads.empty()) reads.push_back(last);
		if (reads.size() != sizeof...(In)) smartFail("%s needs %d layers, but its stage reads %d. name them", name, (int)sizeof...(In), (int)reads.size());
		const void *types[] = {&smartDetail::TypeOf<In>::tag...};
		const char *names[] = {smartDetail::nameOf<In>()...};
		for (size_t i = 0; i < reads.size(); i++)
			if (nodes[reads[i]].layer->type != types[i]) smartFail("stage %s reads %s, but %s is %s", name, names[i], nodes[reads[i]].name, nodes[reads[i]].layer->typeName);
		return connectChecked<Out>(name, shape, std::move(reads), std::move(step));
	}
	template <typename Out>
	smartLayer<Out> connectChecked(const char *name, const smartLayerShape *shape, std::vector<int> reads, std::unique_ptr<smartDetail::Step> step)
	{
		if (into >= 0) // another version of a stage
		{
			Node &node = nodes[into];
			for (int from : reads) if (from >= into) smartFail("%s cannot read %s, which is not before its stage", name, nodes[from].name);
			if (node.layer->type != &smartDetail::TypeOf<Out>::tag) smartFail("%s makes %s, but its stage %s makes %s", name, smartDetail::nameOf<Out>(), node.name, node.layer->typeName);
			for (const Version &version : node.versions) if (version.name == name) smartFail("stage %s already has a version called %s", node.name, name);
			node.versions.push_back({name, std::shared_ptr<smartDetail::Step>(std::move(step)), std::move(reads)});
			return {into, this};
		}
		Node &node = addNode<Out>(name);
		node.step = std::move(step);
		node.reads = std::move(reads);
		node.versions.push_back({node.name, node.step, node.reads});
		node.sync = syncNext;
		syncNext = false;
		if (shape) { node.resizes = true; node.shape = *shape; }
		last = (int)nodes.size() - 1;
		return {last, this};
	}

	template <size_t... i, typename Arguments> std::vector<int> indices(const Arguments &arguments, std::index_sequence<i...>) const { return {indexOf(std::get<i>(arguments))...}; }
	template <size_t first, size_t... i, typename Arguments> static auto holdFrom(const Arguments &arguments, std::index_sequence<i...>)
	{
		return std::tuple<decltype(smartDetail::hold(std::get<first + i>(arguments)))...>(smartDetail::hold(std::get<first + i>(arguments))...);
	}
	template <typename Parameters, size_t... i> static auto viewTypes(std::index_sequence<i...>)
	{
		static_assert((!std::is_void<typename smartDetail::ViewOf<typename std::tuple_element<i, Parameters>::type>::type>::value && ...), "Smart CUDA: a stage reads its layers as smartView<T>");
		return std::tuple<typename std::remove_const<typename smartDetail::ViewOf<typename std::tuple_element<i, Parameters>::type>::type>::type...>();
	}
	template <typename Parameters, size_t... i> static auto memoryTypes(std::index_sequence<i...>)
	{
		return std::tuple<typename std::remove_const<typename smartDetail::ElementOf<typename std::tuple_element<i, Parameters>::type>::type>::type...>();
	}
	template <typename... Views, typename... Layers> static constexpr bool sameTypes(std::tuple<Views...> *, std::tuple<smartLayer<Layers>...> *)
	{
		if constexpr (sizeof...(Layers) == 0) return true;
		else return std::is_same<std::tuple<Views...>, std::tuple<Layers...>>::value;
	}
	template <typename Arguments, size_t... i> static auto firstTypes(std::index_sequence<i...>) { return std::tuple<typename std::tuple_element<i, Arguments>::type...>(); }

	template <typename... P, typename... A>
	auto addKernel(const char *name, const smartLayerShape *shape, void (*kernel)(P...), const A &...arguments)
	{
		constexpr int given = smartDetail::countLayers<A...>(), inputs = given > 0 ? given : 1;
		static_assert(smartDetail::layersFirst<A...>(), "Smart CUDA: give the layers that a stage reads first, then its other arguments");
		static_assert((!std::is_reference<P>::value && ...), "Smart CUDA: this is not a kernel. write a normal function as a lambda");
		constexpr bool fits = sizeof...(P) == sizeof...(A) - given + inputs + 1;
		static_assert(fits, "Smart CUDA: a stage needs a kernel with its inputs first, then its output, and then one parameter for each extra argument");
		if constexpr (fits)
		{
			typedef std::tuple<P...> Parameters;
			typedef typename smartDetail::ViewOf<typename std::tuple_element<inputs, Parameters>::type>::type Out;
			static_assert(!std::is_void<Out>::value && !std::is_const<Out>::value, "Smart CUDA: after its inputs, the kernel of a stage needs its output, as smartView<T, smartWrite>");
			auto types = viewTypes<Parameters>(std::make_index_sequence<inputs>());
			typedef decltype(firstTypes<std::tuple<A...>>(std::make_index_sequence<given>())) Layers;
			static_assert(sameTypes((decltype(types) *)NULL, (Layers *)NULL), "Smart CUDA: a layer has another element type than the kernel reads");
			auto all = std::tie(arguments...);
			auto held = holdFrom<given>(all, std::make_index_sequence<sizeof...(A) - given>());
			typedef smartDetail::KernelStep<decltype(types), Out, void (*)(P...), decltype(held)> Kernel;
			return connect(name, shape, types, smartLayer<Out>(), indices(all, std::make_index_sequence<given>()), std::unique_ptr<smartDetail::Step>(new Kernel(kernel, std::move(held))));
		}
	}
	template <typename Function, typename... From>
	auto addFunction(const char *name, const smartLayerShape *shape, Function function, const smartLayer<From> &...from)
	{
		constexpr int inputs = sizeof...(From) > 0 ? sizeof...(From) : 1;
		std::vector<int> reads = {indexOf(from)...};
		if constexpr (smartDetail::Signature<Function>::known)
		{
			typedef typename smartDetail::Signature<Function>::type Parameters;
			constexpr bool fits = std::tuple_size<Parameters>::value == inputs + 1;
			static_assert(fits, "Smart CUDA: a stage needs a function with one const smartMemory<T> & for each input, and then its output, smartMemory<T> &");
			if constexpr (fits)
			{
				typedef typename smartDetail::ElementOf<typename std::tuple_element<inputs, Parameters>::type>::type Out;
				static_assert(!std::is_void<Out>::value, "Smart CUDA: the last parameter of the function of a stage is its output, smartMemory<T> &");
				auto types = memoryTypes<Parameters>(std::make_index_sequence<inputs>());
				static_assert(sameTypes((decltype(types) *)NULL, (std::tuple<smartLayer<From>...> *)NULL), "Smart CUDA: a layer has another element type than the function reads");
				typedef smartDetail::FunctionStep<decltype(types), Out, Function> Step;
				return connect(name, shape, types, smartLayer<Out>(), std::move(reads), std::unique_ptr<smartDetail::Step>(new Step(std::move(function))));
			}
		}
		else // auto parameters: the output has the type of the pipeline
		{
			typedef typename std::conditional<(sizeof...(From) > 0), std::tuple<From...>, std::tuple<T>>::type Types;
			typedef smartDetail::FunctionStep<Types, T, Function> Step;
			return connect(name, shape, Types(), smartLayer<T>(), std::move(reads), std::unique_ptr<smartDetail::Step>(new Step(std::move(function))));
		}
	}
	template <typename L> struct ValueOf { typedef void type; };
	template <typename U> struct ValueOf<smartLayer<U>> { typedef U type; };
	template <int given, typename Arguments, size_t... i> static auto valueTypes(std::index_sequence<i...>)
	{
		if constexpr (given == 0) return std::tuple<T>();
		else return std::tuple<typename ValueOf<typename std::tuple_element<i, Arguments>::type>::type...>();
	}
	template <int given, typename Arguments, size_t... i> static auto numberTypes(std::index_sequence<i...>)
	{
		return std::tuple<typename std::decay<decltype(smartDetail::current(smartDetail::hold(std::declval<const typename std::tuple_element<given + i, Arguments>::type &>())))>::type...>();
	}
	// any function: of single values, or of whole layers
	template <typename Function, typename... A>
	auto addAny(const char *name, const smartLayerShape *shape, Function function, const A &...arguments)
	{
		constexpr int given = smartDetail::countLayers<A...>();
		static_assert(smartDetail::layersFirst<A...>(), "Smart CUDA: give the layers that a stage reads first, then its other arguments");
		typedef std::tuple<A...> Arguments;
		typedef decltype(valueTypes<given, Arguments>(std::make_index_sequence<given>())) Values;
		typedef decltype(numberTypes<given, Arguments>(std::make_index_sequence<sizeof...(A) - given>())) Numbers;
		if constexpr (smartDetail::TakesElements<Function, Values, Numbers>::value)
		{
			typedef smartDetail::ResultOf<Function, Values, Numbers> Result;
			typedef typename Result::type Out;
			static_assert(!std::is_void<Out>::value, "Smart CUDA: a function of single values has to return the new value");
			static_assert(Result::bytes <= 4096, "Smart CUDA: too many layers for one kernel, about 100 is the most. use p.stack(), or several stages");
			if (shape) smartFail("stage %s works on each element, so it cannot have another shape. use p.resize()", name);
			auto all = std::tie(arguments...);
			auto held = holdFrom<given>(all, std::make_index_sequence<sizeof...(A) - given>());
			typedef smartDetail::ElementStep<Values, Out, Function, decltype(held)> Step;
			return connect(name, shape, Values(), smartLayer<Out>(), indices(all, std::make_index_sequence<given>()), std::unique_ptr<smartDetail::Step>(new Step(function, std::move(held))));
		}
		else
		{
			static_assert(given == sizeof...(A), "Smart CUDA: this function cannot be called with one value from each layer, and then these numbers. it needs as many parameters, and smartAnywhere");
			if constexpr (given == sizeof...(A)) return addFunction(name, shape, std::move(function), arguments...);
		}
	}
	template <typename U> smartLayer<U> joinLayers(const char *name, int direction, const std::vector<smartLayer<U>> &layers)
	{
		if (layers.size() < 2) smartFail("stage %s: it needs at least 2 layers to join", name);
		std::vector<int> reads;
		for (const auto &layer : layers) reads.push_back(indexOf(layer));
		return reshaping(connectChecked<U>(name, NULL, std::move(reads), std::unique_ptr<smartDetail::Step>(new smartDetail::JoinStep<U>((int)layers.size(), direction))));
	}
	template <typename U, typename... More> static std::vector<smartLayer<U>> listOf(const smartLayer<U> &first, const smartLayer<More> &...more)
	{
		static_assert((std::is_same<U, More>::value && ...), "Smart CUDA: only layers of the same type can be joined. smartOps::convert<float> changes it");
		return {first, more...};
	}
	template <typename U> static std::function<smartSize()> later(const U &value) { return [value]() { return (smartSize)smartDetail::current(value); }; } // a number or a knob
	template <typename U> smartLayer<U> reshaping(smartLayer<U> layer) { nodes[layer.index].resizes = true; return layer; }

	template <typename Function> struct NoPointer : std::enable_if<!std::is_pointer<typename std::decay<Function>::type>::value && !std::is_same<Function, smartLayerShape>::value> {};

public:
	smartPipeline() { addNode<T>("input"); }
	smartPipeline(const smartPipeline &) = delete;
	smartPipeline &operator=(const smartPipeline &) = delete;

	// ---- inputs

	// the first input, which run() gets
	smartLayer<T> input() const { return {0, this}; }
	// another one, of any type. give it its data with setInput(), before the first run
	template <typename U = T> smartLayer<U> input(const char *name)
	{
		addNode<U>(name);
		return {(int)nodes.size() - 1, this};
	}

	// ---- stages

	// adds a kernel: first the layers that it reads, then its output, then its extra arguments.
	//     p.add("blur", blur, 3);                      reads the stage before
	//     p.add("mix", mix, soft, lines, 0.5f);        reads the layers soft and lines
	// it runs once for each element of its output: smartX(), smartY() and smartZ() are the position
	template <typename... P, typename... A>
	auto add(const char *name, void (*kernel)(P...), const A &...arguments) { return addKernel(name, NULL, kernel, arguments...); }
	// the same, with an output of another shape: p.add("smaller", {320, 240}, smaller);
	template <typename... P, typename... A>
	auto add(const char *name, smartLayerShape shape, void (*kernel)(P...), const A &...arguments) { return addKernel(name, &shape, kernel, arguments...); }

	// adds any other function, for example with several kernels or Thrust. the layers that it reads can follow:
	//     p.add("sort", [](const smartMemory<float> &in, smartMemory<float> &out) { ... });
	// or a function of single values, which runs for every element: one value from each layer, then the numbers and knobs.
	// see smartOps for those that exist. your own is a smartAnywhere lambda, a struct, or smartCall<name>:
	//     p.add("mean", smartOps::average, a, b, c);
	//     p.add("mix", smartCall<mix>, a, b, 0.5f);    with smartAnywhere float mix(float a, float b, float how)
	template <typename Function, typename... A, typename = typename NoPointer<Function>::type>
	auto add(const char *name, Function function, const A &...arguments) { return addAny(name, NULL, std::move(function), arguments...); }
	template <typename Function, typename... A, typename = typename NoPointer<Function>::type>
	auto add(const char *name, smartLayerShape shape, Function function, const A &...arguments) { return addAny(name, &shape, std::move(function), arguments...); }
	template <typename R, typename... P, typename... A, typename = typename std::enable_if<!std::is_void<R>::value>::type>
	void add(const char *, R (*)(P...), const A &...) { static_assert(std::is_void<R>::value, "Smart CUDA: give a normal function as smartCall<name>. it needs smartAnywhere"); }

	// ---- shapes

	// layers of the same shape and type as one array with one more direction: numbers become rows, pictures become planes, volumes 4D.
	// any number of them:  p.stack("all", a, b, c);   or a std::vector of layers
	template <typename U, typename... More>
	smartLayer<U> stack(const char *name, const smartLayer<U> &first, const smartLayer<More> &...more)
	{
		static_assert((std::is_same<U, More>::value && ...), "Smart CUDA: only layers of the same type can be stacked. smartOps::convert<float> changes it");
		return stack(name, std::vector<smartLayer<U>>{first, more...});
	}
	template <typename U> smartLayer<U> stack(const char *name, const std::vector<smartLayer<U>> &layers)
	{
		if (layers.size() < 2) smartFail("stage %s: a stack needs at least 2 layers", name);
		std::vector<int> reads;
		for (const auto &layer : layers) reads.push_back(indexOf(layer));
		return reshaping(connectChecked<U>(name, NULL, std::move(reads), std::unique_ptr<smartDetail::Step>(new smartDetail::StackStep<U>((int)layers.size()))));
	}
	// layers next to each other, in a direction that they already have. in this direction, their sizes can be different.
	// joinX: side by side. joinY: one below the other. joinZ: more planes. joinW: more volumes.
	//     p.joinX("wide", left, right);    or a std::vector of layers
	template <typename U, typename... More> smartLayer<U> joinX(const char *name, const smartLayer<U> &first, const smartLayer<More> &...more) { return joinLayers(name, 0, listOf(first, more...)); }
	template <typename U, typename... More> smartLayer<U> joinY(const char *name, const smartLayer<U> &first, const smartLayer<More> &...more) { return joinLayers(name, 1, listOf(first, more...)); }
	template <typename U, typename... More> smartLayer<U> joinZ(const char *name, const smartLayer<U> &first, const smartLayer<More> &...more) { return joinLayers(name, 2, listOf(first, more...)); }
	template <typename U, typename... More> smartLayer<U> joinW(const char *name, const smartLayer<U> &first, const smartLayer<More> &...more) { return joinLayers(name, 3, listOf(first, more...)); }
	template <typename U> smartLayer<U> joinX(const char *name, const std::vector<smartLayer<U>> &layers) { return joinLayers(name, 0, layers); }
	template <typename U> smartLayer<U> joinY(const char *name, const std::vector<smartLayer<U>> &layers) { return joinLayers(name, 1, layers); }
	template <typename U> smartLayer<U> joinZ(const char *name, const std::vector<smartLayer<U>> &layers) { return joinLayers(name, 2, layers); }
	template <typename U> smartLayer<U> joinW(const char *name, const std::vector<smartLayer<U>> &layers) { return joinLayers(name, 3, layers); }
	// a part of a layer, like slice(): elements in 1D, rows in 2D, planes in 3D, volumes in 4D. nothing is copied. start can be a knob
	template <typename U, typename Start = int, typename Count = int>
	smartLayer<U> part(const char *name, const smartLayer<U> &from, const Start &start, const Count &count = 1)
	{
		std::unique_ptr<smartDetail::PartStep<U>> step(new smartDetail::PartStep<U>());
		step->start = later(start);
		step->count = later(count);
		return reshaping(connectChecked<U>(name, NULL, {indexOf(from)}, std::move(step)));
	}
	// so many equal parts, called "name 0", "name 1"... nothing is copied
	template <typename U> std::vector<smartLayer<U>> split(const char *name, const smartLayer<U> &from, int parts)
	{
		if (parts < 1) smartFail("%s: split it into 1 part or more", name);
		const int source = indexOf(from);
		std::vector<std::string> names; // name itself can be p.name(i), which moves when a layer is added
		for (int i = 0; i < parts; i++) names.push_back(std::string(name) + " " + std::to_string(i));
		for (const std::string &n : names) checkName(n.c_str()); // all of them first, so that an error adds none
		std::vector<smartLayer<U>> result;
		for (int i = 0; i < parts; i++)
		{
			std::unique_ptr<smartDetail::PartStep<U>> step(new smartDetail::PartStep<U>());
			step->part = i;
			step->parts = parts;
			result.push_back(reshaping(connectChecked<U>(names[i].c_str(), NULL, {source}, std::move(step))));
		}
		return result;
	}
	// the same area with more or fewer elements. 0: as many as before.
	//     p.resize("small", photo, {320, 240});    p.resize("rain", rain, terrain); has the shape of terrain
	template <typename U> smartLayer<U> resize(const char *name, const smartLayer<U> &from, smartLayerShape shape, smartResizing how = smartSmooth)
	{
		checkResizing<U>(name, how);
		return connectChecked<U>(name, &shape, {indexOf(from)}, std::unique_ptr<smartDetail::Step>(new smartDetail::ResizeStep<U>(how == smartNearest, false)));
	}
	template <typename U, typename V> smartLayer<U> resize(const char *name, const smartLayer<U> &from, const smartLayer<V> &like, smartResizing how = smartSmooth)
	{
		checkResizing<U>(name, how);
		return reshaping(connectChecked<U>(name, NULL, {indexOf(from), indexOf(like)}, std::unique_ptr<smartDetail::Step>(new smartDetail::ResizeStep<U>(how == smartNearest, true))));
	}

	// ---- trying things out

	// a number that can change between two runs, for example with the arrow keys in a window. give it to stages as an argument.
	//     auto radius = p.knob("radius", 3, 0, 20);
	//     p.add("blur", blur, radius);
	//     radius = 5;                              or p.turn("radius", 5)
	// step is what one key press changes. 0: 1 for whole numbers, and else 1 % of the way
	template <typename V> smartKnob<V> knob(const char *name, V start, double low, double high, double step = 0)
	{
		static_assert(std::is_arithmetic<V>::value, "Smart CUDA: a knob is a number");
		for (const auto &k : allKnobs) if (k->name == name) smartFail("this pipeline already has a knob called %s", name);
		const double first = smartDetail::knobValue(name, start);
		if (!(low < high) || !(first >= low && first <= high) || !(step >= 0)) smartFail("knob %s: it needs low < high, and must start between them", name);
		if (step == 0) step = std::is_integral<V>::value ? 1 : (high - low) / 100;
		allKnobs.push_back(std::make_shared<smartDetail::Knob>(smartDetail::Knob{name, first, first, low, high, step, smartDetail::fitsKnob<V, double>, std::is_integral<V>::value}));
		return smartKnob<V>(allKnobs.back());
	}
	void turn(const char *name, double value)
	{
		smartDetail::Knob &k = findKnob(name);
		if (!(value >= k.low && value <= k.high)) smartFail("%s goes from %g to %g, not to %g", name, k.low, k.high, value);
		if (!k.fits(value)) smartFail("%s cannot be %g: this is too large or too small for the type of the knob", name, value);
		k.value = value;
	}
	// other types than double: what gets lost in double is an error for a knob of whole numbers
	template <typename V, typename = typename std::enable_if<std::is_arithmetic<V>::value && !std::is_same<V, double>::value>::type> void turn(const char *name, V value)
	{
		double v = smartDetail::knobValue(name, value);
		if constexpr (std::is_floating_point<V>::value)
		{
			const V whole = std::trunc(value);
			if (findKnob(name).whole && whole != (V)trunc(v) && whole != 0) v = (double)whole; // the fraction had rounded it up
			if (!smartDetail::fitsKnob<double>(value) || (findKnob(name).whole && whole != (V)trunc(v))) smartFail("%s cannot be %.20Lg, because a knob cannot hold this number", name, (long double)value);
		}
		turn(name, v);
	}
	const std::vector<std::shared_ptr<smartDetail::Knob>> &knobs() const { return allKnobs; }

	// another kernel or function for a stage that exists. chooseVersion() switches between them. the first version has the name of the stage.
	//     p.addVersion("blur", "median", median, radius);
	// it reads the same layer as the stage. if it needs several, or others, name them as in add()
	template <typename Function, typename... A>
	void addVersion(const char *stage, const char *version, Function function, const A &...arguments)
	{
		struct Into { int &i; ~Into() { i = -1; } } done{into};
		into = findStage(stage);
		if constexpr (std::is_pointer<Function>::value) addKernel(version, NULL, function, arguments...);
		else addAny(version, NULL, std::move(function), arguments...);
	}
	void chooseVersion(const char *stage, const char *version)
	{
		const int i = findStage(stage);
		chooseVersion(stage, findVersion(i, version));
	}
	void chooseVersion(const char *stage, int version)
	{
		const int i = findStage(stage);
		Node &node = nodes[i];
		if (version < 0 || version >= (int)node.versions.size()) smartFail("stage %s has versions 0 to %d, not %d", stage, (int)node.versions.size() - 1, version);
		node.version = version;
		node.step = node.versions[version].step;
		node.reads = node.versions[version].reads;
		if (!canDisable(i)) node.enabled = true;
	}
	int versions(int i) const { return i >= 0 && i < (int)nodes.size() ? (int)nodes[i].versions.size() : 0; }
	int version(int i) const { return versions(i) > 0 ? nodes[i].version : 0; }
	const char *versionName(int i) const { return versions(i) > 0 ? nodes[i].versions[nodes[i].version].name.c_str() : ""; }

	// all knobs, versions, and what is switched off. it is small, and holds no data
	smartSettings settings() const
	{
		smartSettings s;
		for (const auto &k : allKnobs) s.knobs.push_back({k->name, k->value});
		for (int i = 0; i < (int)nodes.size(); i++) if (nodes[i].step) s.stages.push_back({nodes[i].name, versionName(i), nodes[i].enabled});
		return s;
	}
	// back to these. what is not in them stays as it is. if something is wrong with them, nothing changes
	void useSettings(const smartSettings &s)
	{
		const smartSettings old = settings();
		try { apply(s); }
		catch (...) { apply(old); throw; }
	}
	void saveSettings(const char *path) const
	{
		const smartSettings s = settings();
		std::string all;
		auto plain = [](const std::string &name) { if (name.find_first_of("\t\r\n") != std::string::npos) smartFail("a name with a tab or a new line cannot be saved"); return name; };
		for (const auto &k : s.knobs) all += "knob\t" + plain(k.name) + "\t" + smartDetail::NumberText(k.value == trunc(k.value) && fabs(k.value) < 1e20 ? "%.0f" : "%.17g", k.value).text + "\n";
		for (const auto &stage : s.stages) all += "stage\t" + plain(stage.name) + "\t" + (stage.on ? "on" : "off") + "\t" + plain(stage.version) + "\n";
		FILE *file = fopen(path, "w");
		if (file == NULL) smartFail("cannot write %s", path);
		const bool written = fwrite(all.data(), 1, all.size(), file) == all.size();
		if (fclose(file) != 0 || !written) smartFail("cannot write %s", path);
	}
	void loadSettings(const char *path)
	{
		FILE *file = fopen(path, "r");
		if (file == NULL) smartFail("cannot open %s", path);
		std::string all;
		char part[1024];
		for (size_t n; (n = fread(part, 1, sizeof(part), file)) > 0;) all.append(part, n);
		fclose(file);
		smartSettings s;
		int number = 0;
		for (size_t at = 0; at < all.size();)
		{
			size_t end = all.find('\n', at);
			if (end == std::string::npos) end = all.size();
			std::string line = all.substr(at, end - at);
			at = end + 1;
			number++;
			if (!line.empty() && line.back() == '\r') line.pop_back();
			if (line.empty()) continue;
			std::vector<std::string> words(1);
			for (char c : line) if (c == '\t') words.emplace_back(); else words.back() += c;
			char *rest = NULL;
			if (words.size() == 3 && words[0] == "knob" && !words[2].empty())
			{
				size_t point = words[2].find('.');
				if (point == std::string::npos) point = words[2].find(','); // 0.3.3 wrote one in some languages
				std::string text = words[2];
				if (point != std::string::npos) { words[2][point] = '.'; text.replace(point, 1, smartDetail::DecimalPoint().text); }
				const double value = strtod(text.c_str(), &rest);
				for (const auto &k : allKnobs)
					if (k->name == words[1] && k->whole && !exactly(words[2], value)) smartFail("line %d of %s: %s cannot be %s, because a knob cannot hold this number exactly", number, path, words[1].c_str(), words[2].c_str());
				s.knobs.push_back({words[1], value});
				if (*rest == 0) continue;
			}
			else if (words.size() == 4 && words[0] == "stage" && (words[2] == "on" || words[2] == "off")) { s.stages.push_back({words[1], words[3], words[2] == "on"}); continue; }
			smartFail("line %d of %s is not a setting: %s", number, path, line.c_str());
		}
		useSettings(s);
	}

	// how different is a layer with other settings? runs the pipeline twice, with these settings and then with the current ones,
	// on the same inputs. functions with side effects do them twice too
	smartChange compare(const smartSettings &before, int i)
	{
		checkLayer(i);
		const smartSettings now = settings();
		smartChange change;
		try
		{
			useSettings(before);
			run();
			change.before = nodes[source(i)].layer->copy();
			change.millisecondsBefore = i > 0 ? milliseconds(i) : 0;
			change.allMillisecondsBefore = milliseconds();
		}
		catch (...) { useSettings(now); throw; }
		useSettings(now);
		run();
		change.millisecondsNow = i > 0 ? milliseconds(i) : 0;
		change.allMillisecondsNow = milliseconds();
		nodes[source(i)].layer->compare(*change.before, change);
		return change;
	}
	smartChange compare(const smartSettings &before, const char *name) { return compare(before, find(name)); }
	template <typename U> smartChange compare(const smartSettings &before, const smartLayer<U> &which) { return compare(before, indexOf(which)); }

	// a stage that is switched off passes its first input on
	void enable(const char *name, bool on = true)
	{
		const int i = findStage(name);
		if (!on && nodes[i].resizes) smartFail("stage %s has an output shape of its own, so it cannot be switched off", name);
		if (!on && !canDisable(i)) smartFail("stage %s makes another type than it reads, so it cannot be switched off", name);
		nodes[i].enabled = on;
	}
	bool enabled(int i) const { return i < 0 || i >= (int)nodes.size() || nodes[i].enabled; }
	bool resizes(int i) const { return i > 0 && i < (int)nodes.size() && nodes[i].resizes; } // was it added with a shape?
	bool canDisable(int i) const { return i > 0 && i < (int)nodes.size() && nodes[i].step && !nodes[i].resizes && nodes[i].layer->type == nodes[nodes[i].reads[0]].layer->type; }

	// ---- where, and when

	// runs all stages on this GPU, or one of them. data from another GPU is copied when a stage needs it.
	// without it, they run on the GPU that holds the first input
	void useDevice(int gpu) { checkDevice(gpu); device = gpu; }
	void useDevice(const char *name, int gpu) { checkDevice(gpu); nodes[findStage(name)].device = gpu; }

	// the next stage starts when all stages before it are done, on all GPUs. errors in them are thrown there.
	// only needed if a function uses something that the pipeline does not know. joins wait for their inputs by themselves
	void sync() { syncNext = true; }

	// until everything is done, on all GPUs. throws if a kernel failed
	void wait() const
	{
		std::vector<bool> done(smartDeviceCount() + 1, false);
		for (const Node &node : nodes)
		{
			if (node.layer->empty() || done[node.layer->device()]) continue;
			done[node.layer->device()] = true;
			smartOnDevice on(node.layer->device());
			smartWait();
		}
	}

	// ---- running

	// gives an input its data, for the next runs.
	// GPU memory is borrowed, not copied: keep it alive and unchanged for as long as you look at that layer
	template <typename U, typename V, int location>
	void setInput(const smartLayer<U> &to, const smartMemory<V, location> &data)
	{
		static_assert(std::is_same<typename std::remove_const<V>::type, U>::value, "Smart CUDA: this input has another element type");
		place(inputAt(to), data);
	}
	// a temporary is taken over by the pipeline
	template <typename U> void setInput(const smartLayer<U> &to, smartMemory<U> &&data)
	{
		smartDetail::LayerOf<U> &layer = inputAt(to);
		smartOnDevice on(data.device());
		auto kept = mine(data) ? copyOf(data) : std::move(data);
		swap(layer.memory, kept);
		layer.shared = false;
	}
	// unified memory cannot be taken over, so a temporary is copied
	template <typename U> void setInput(const smartLayer<U> &to, smartMemory<U, smartUnified> &&data)
	{
		if (!data.owns()) { setInput(to, static_cast<const smartMemory<U, smartUnified> &>(data)); return; }
		(void)inputAt(to); // checks it
		smartOnDevice on(data.device());
		setInput(to, copyOf(data));
	}

	// runs all stages. returns the output of the last one, borrowed: it is valid until the next run.
	// if that has another type than the pipeline, this is empty: use layer()
	template <typename U, int location> smartMemory<T> run(const smartMemory<U, location> &data) { setInput(input(), data); return run(); }
	smartMemory<T> run(smartMemory<T> &&data) { setInput(input(), std::move(data)); return run(); }
	template <typename U> smartMemory<T> run(smartMemory<U, smartUnified> &&data) { setInput(input(), std::move(data)); return run(); }
	// again, with the same inputs
	smartMemory<T> run()
	{
		if (nodes[0].layer->empty()) smartFail("there is no input to run");
		for (const Node &node : nodes) if (!node.step && node.layer->empty()) smartFail("the input %s has no data. use setInput() before the run", node.name);
		for (const Node &node : nodes) if (!node.step && node.layer->shared) { smartOnDevice on(node.layer->device()); smartDetail::waitForOtherDevices(); }
		ran = false;
		runs++;
		const int home = device >= 0 ? device : nodes[0].layer->device();
		if (severalDevices(home))
			for (Node &node : nodes)
				if (!node.step) { smartOnDevice on(node.layer->device()); node.begin.record(); }
		std::vector<int> latest(smartDeviceCount() + 1, -1); // the last stage on each GPU
		for (size_t i = 0; i < nodes.size(); i++)
		{
			Node &node = nodes[i];
			node.timed = false;
			if (node.sync) wait();
			if (!node.step || !node.enabled) continue;
			const int gpu = node.device >= 0 ? node.device : home;
			smartOnDevice on(gpu);
			node.after = latest[gpu];
			if (node.after < 0) node.begin.record();
			try
			{
				inputs.resize(node.reads.size());
				smartDetail::AnyLayer **in = inputs.data();
				for (size_t k = 0; k < node.reads.size(); k++)
				{
					const Node &from = nodes[source(node.reads[k])];
					in[k] = &from.layer->on(gpu, runs, from.step ? from.end : from.begin);
				}
				smartSize n[4];
				node.step->shape(in, n);
				for (int d = 0; d < 4; d++) if (node.shape.n[d] != 0) n[d] = node.shape.n[d];
				smartLabel label(node.name); // for NVIDIA Nsight
				if (!node.step->share(in, *node.layer))
				{
					node.layer->make(n);
					node.step->run(in, *node.layer);
				}
			}
			catch (const smartError &e) { smartFail("stage %s: %s", node.name, e.what() + strlen("Smart CUDA: ")); }
			node.end.record();
			node.timed = true;
			latest[gpu] = (int)i;
		}
		if (syncNext) wait();
		smartDetail::checkStarted("running the pipeline");
		ran = true;
		const int result = source(last);
		if (nodes[result].layer->type != &smartDetail::TypeOf<T>::tag) return smartMemory<T>();
		return holder<T>(result).memory.borrow();
	}

	// ---- matrices: x is the column, y is the row. planes and volumes are more matrices

	// matrix times matrix: a.sizeX() == b.sizeY(). or times a 1D layer, as a vector: a.sizeX() == v.sizeX()
	template <typename U, typename V> smartLayer<U> multiply(const char *name, const smartLayer<U> &a, const smartLayer<V> &b)
	{
		static_assert(std::is_same<U, V>::value && std::is_arithmetic<U>::value, "Smart CUDA: both matrices need the same type of numbers. smartOps::convert<float> changes it. for element by element, use smartOps::product");
		return reshaping(connectChecked<U>(name, NULL, {indexOf(a), indexOf(b)}, std::unique_ptr<smartDetail::Step>(new smartDetail::MultiplyStep<U>())));
	}
	template <typename U> smartLayer<U> transpose(const char *name, const smartLayer<U> &a)
	{
		return reshaping(connectChecked<U>(name, NULL, {indexOf(a)}, std::unique_ptr<smartDetail::Step>(new smartDetail::TransposeStep<U>())));
	}
	// the sum of a * b over all elements, as a layer with one element. it can be given to operators with any other layer.
	// it is added up as double, and whole numbers as 64-bit
	template <typename U, typename V> auto dot(const char *name, const smartLayer<U> &a, const smartLayer<V> &b)
	{
		static_assert(std::is_same<U, V>::value && std::is_arithmetic<U>::value, "Smart CUDA: both layers need the same type of numbers. smartOps::convert<float> changes it");
		typedef typename std::conditional<std::is_integral<U>::value, long long, U>::type Out;
		return reshaping(connectChecked<Out>(name, NULL, {indexOf(a), indexOf(b)}, std::unique_ptr<smartDetail::Step>(new smartDetail::DotStep<U, Out>())));
	}

private:
	template <typename U> static void checkResizing(const char *name, smartResizing how)
	{
		if (!std::is_arithmetic<U>::value && how != smartNearest) smartFail("stage %s: only numbers can be resized smoothly. use smartNearest", name);
	}
	// is value the number that was written, up to its fraction? written as 12, 12.5 or 1.25e1. for knobs of whole numbers
	static bool exactly(const std::string &written, double value)
	{
		const char *c = written.c_str();
		if (*c == '-' || *c == '+') c++;
		std::string digits;
		for (; *c >= '0' && *c <= '9'; c++) digits += *c;
		long point = (long)digits.size(); // how many digits are before the point
		if (*c == '.') for (c++; *c >= '0' && *c <= '9'; c++) digits += *c;
		if (digits.empty()) return false;
		if (*c == 'e' || *c == 'E')
		{
			const char *power = c + 1, *first = power + (*power == '-' || *power == '+');
			if (*first < '0' || *first > '9') return false;
			char *end;
			const long p = strtol(power, &end, 10);
			point += p < -100000 ? -100000 : p > 100000 ? 100000 : p;
			c = end;
		}
		if (*c != 0 || !(fabs(value) < INFINITY)) return false;
		std::string whole = digits.substr(0, point < 0 ? 0 : (size_t)point);
		const size_t first = whole.find_first_not_of('0');
		whole = first == std::string::npos ? std::string() : whole.substr(first);
		if (!whole.empty() && point > (long)digits.size()) whole.append((size_t)(point - (long)digits.size()), '0');
		char number[400];
		snprintf(number, sizeof(number), "%.0f", trunc(fabs(value)));
		if ((whole.empty() ? std::string("0") : whole) == number) return true;
		return written == smartDetail::NumberText("%.17g", value).text; // how saveSettings() wrote large numbers until 0.3.2
	}
	smartDetail::Knob &findKnob(const std::string &name) const
	{
		for (const auto &k : allKnobs) if (k->name == name) return *k;
		smartFail("this pipeline has no knob called %s", name.c_str());
	}
	int findVersion(int i, const std::string &version) const
	{
		for (size_t v = 0; v < nodes[i].versions.size(); v++) if (nodes[i].versions[v].name == version) return (int)v;
		smartFail("stage %s has no version called %s", nodes[i].name, version.c_str());
	}
	void apply(const smartSettings &s)
	{
		for (const auto &k : s.knobs) turn(k.name.c_str(), k.value);
		for (const auto &stage : s.stages)
		{
			chooseVersion(stage.name.c_str(), stage.version.c_str());
			enable(stage.name.c_str(), stage.on);
		}
	}
	bool severalDevices(int home) const
	{
		for (const Node &node : nodes) if (node.step ? node.device >= 0 && node.device != home : node.layer->device() != home) return true;
		return false;
	}
	static void checkDevice(int gpu) { if (gpu < 0 || gpu >= smartDeviceCount()) smartFail("there is no GPU %d. this computer has %d", gpu, smartDeviceCount()); }
	template <typename U> smartDetail::LayerOf<U> &inputAt(const smartLayer<U> &to)
	{
		const int i = indexOf(to);
		if (nodes[i].step) smartFail("%s is a stage, not an input", nodes[i].name);
		return holder<U>(i);
	}
	// is this memory part of the pipeline, for example an earlier result?
	template <typename U, int location> bool mine(const smartMemory<U, location> &data) const
	{
		for (const Node &node : nodes) if (node.layer->overlaps((const char *)data.data(), (const char *)(data.data() + data.size()))) return true;
		return false;
	}
	template <typename U, int location> static auto copyOf(const smartMemory<U, location> &data)
	{
		auto copy = smartOwn<typename std::remove_const<U>::type>(data.sizeX(), data.sizeY(), data.sizeZ(), data.sizeW());
		copy = data;
		return copy;
	}
	template <typename U, typename V, int location>
	void place(smartDetail::LayerOf<U> &layer, const smartMemory<V, location> &data)
	{
		if constexpr (location == smartUnified)
		{
			const auto onGpu = smartDetail::asDevice(data);
			place(layer, onGpu);
			layer.shared = true;
		}
		else
		{
			layer.shared = false;
			smartOnDevice on(location == smartDevice ? data.device() : device >= 0 ? device : smartCurrentDevice());
			if (data.size() == 0) { smartMemory<U> none; swap(layer.memory, none); return; }
			if (mine(data)) // the next lines could free or overwrite it
			{
				auto copy = copyOf(data);
				swap(layer.memory, copy);
				return;
			}
			if constexpr (location == smartDevice && std::is_same<V, U>::value) { auto same = data.borrow(); swap(layer.memory, same); }
			else
			{
				smartMemory<U> &copied = layer.copied;
				if (copied.sizeX() != data.sizeX() || copied.sizeY() != data.sizeY() || copied.sizeZ() != data.sizeZ() || copied.sizeW() != data.sizeW() || copied.device() != smartCurrentDevice())
				{
					auto fresh = copyOf(data);
					swap(copied, fresh);
				}
				else copied = data;
				auto same = copied.borrow();
				swap(layer.memory, same);
			}
		}
	}

public:
	// ---- looking inside

	int size() const { return (int)nodes.size() - 1; } // layers go from 0, the input, to size()
	bool hasRun() const { return ran; }
	bool isOn(int i) const { return i >= 0 && i < (int)nodes.size() && nodes[i].enabled; }
	const char *name(int i) const { return i >= 0 && i < (int)nodes.size() ? nodes[i].name : "?"; }
	const std::vector<int> &reads(int i) const { if (i < 0 || i >= (int)nodes.size()) smartFail("this pipeline has no layer %d", i); return nodes[i].reads; } // the layers that a stage reads

	// the output of a stage, borrowed. the same as its first input, if the stage is switched off
	template <typename U = T> smartMemory<U> layer(int i) const
	{
		checkLayer(i);
		return holder<U>(source(i)).memory.borrow();
	}
	template <typename U = T> smartMemory<U> layer(const char *name) const { return layer<U>(find(name)); }
	template <typename U> smartMemory<U> layer(const smartLayer<U> &which) const { return layer<U>(indexOf(which)); }

	// any layer to look at: as float, or as a picture if isPicture(i). other types cannot be shown
	bool isNumber(int i) const { checkLayer(i); return nodes[source(i)].layer->isNumber; }
	bool isPicture(int i) const { checkLayer(i); return nodes[source(i)].layer->isPicture; }
	smartMemory<float> numbers(int i) const { checkLayer(i); return nodes[source(i)].layer->numbers(); }
	smartMemory<uchar4> picture(int i) const { checkLayer(i); return nodes[source(i)].layer->picture(); }

	// how long a stage took in the last run, on its GPU, with copying its input from another one.
	// 0 is the whole pipeline: with several GPUs, the one that took longest. waits for the stage
	float milliseconds(int i = 0) const
	{
		checkLayer(i);
		if (i > 0) return nodes[i].timed ? between(i, i) : 0;
		float longest = 0;
		for (int gpu = 0; gpu < smartDeviceCount() || gpu == 0; gpu++)
		{
			int first = -1, end = -1;
			for (int k = 0; k < (int)nodes.size(); k++) if (nodes[k].timed && nodes[k].end.device == gpu) { if (first < 0) first = k; end = k; }
			if (first >= 0 && between(first, end) > longest) longest = between(first, end);
		}
		return longest;
	}

	// all layers in one picture, for smartSave or a window. their order is that of the layers, row by row
	smartMemory<uchar4> overview(int w, int h) const
	{
		checkLayer(0);
		const smartDetail::Overview places = placesFor(w, h);
		smartOnDevice on(device >= 0 ? device : nodes[0].layer->device());
		auto all = smartOwn<uchar4>(w, h);
		smartFill(all, make_uchar4(16, 16, 16, 255));
		for (int i = 0; i < (int)nodes.size(); i++)
		{
			if (isPicture(i)) thumbnail(picture(i), all, places, i, smartDetail::Range{0, 1});
			else if (isNumber(i))
			{
				const smartStats s = nodes[source(i)].layer->measure();
				thumbnail(numbers(i), all, places, i, smartDetail::Range{(float)s.low, (float)s.high});
			}
		}
		return all;
	}
	smartDetail::Overview placesFor(int w, int h) const
	{
		smartSize n[4];
		nodes[0].layer->shape(n);
		return smartDetail::Overview((int)nodes.size(), w, h, (double)n[0] / (double)n[1] > 4 ? 4 : (double)n[0] / (double)n[1] < 0.25 ? 0.25 : (double)n[0] / (double)n[1]);
	}

	// how the stages are connected, in the language of Graphviz: dot -Tpng pipeline.dot -o pipeline.png
	std::string graph() const
	{
		std::string text = "digraph pipeline {\n	rankdir=LR;\n	node [shape=box, style=rounded, fontname=\"sans-serif\"];\n";
		char line[400];
		for (size_t i = 0; i < nodes.size(); i++)
		{
			const Node &node = nodes[i];
			smartSize n[4];
			nodes[source((int)i)].layer->shape(n);
			char size[120] = "", time[40] = "", place[40] = "";
			if (ran) snprintf(size, sizeof(size), "\\n%lld x %lld x %lld %s", (long long)n[0], (long long)n[1], (long long)(n[2] * n[3]), node.layer->typeName);
			else snprintf(size, sizeof(size), "\\n%s", node.layer->typeName);
			if (ran && node.timed) snprintf(time, sizeof(time), "\\n%.3f ms", milliseconds((int)i));
			if (node.device >= 0) snprintf(place, sizeof(place), " on GPU %d", node.device);
			std::string name;
			for (const char *c = node.name; *c; c++) { if (*c == '"' || *c == '\\') name += '\\'; name += *c; }
			snprintf(line, sizeof(line), "	n%d [label=\"%s%s%s%s%s\"%s];\n", (int)i, name.c_str(), size, time, place, node.enabled ? "" : "\\n(off)", node.step ? "" : ", style=filled");
			text += line;
			for (int from : node.reads) { snprintf(line, sizeof(line), "	n%d -> n%d;\n", from, (int)i); text += line; }
		}
		return text + "}\n";
	}

	// writes every layer of the last run to a folder: 00_input.png, 01_blur.png..., layers.txt with their values pipeline.dot, the graph, and settings.txt, for loadSettings().
	// without a range, each picture uses its own smallest and largest values
	void save(const char *folder, float low = NAN, float high = NAN, smartColors colors = smartGray) const
	{
		checkLayer(0);
#ifdef _WIN32
		_mkdir(folder);
#else
		mkdir(folder, 0777);
#endif
		char path[1024];
		snprintf(path, sizeof(path), "%s/pipeline.dot", folder);
		FILE *dot = fopen(path, "w");
		if (dot == NULL) smartFail("cannot write to the folder %s", folder);
		const std::string text = graph();
		const bool written = fwrite(text.data(), 1, text.size(), dot) == text.size();
		if (fclose(dot) != 0 || !written) smartFail("cannot write to the folder %s", folder);
		snprintf(path, sizeof(path), "%s/settings.txt", folder);
		saveSettings(path);
		snprintf(path, sizeof(path), "%s/layers.txt", folder);
		FILE *table = fopen(path, "w");
		if (table == NULL) smartFail("cannot write to the folder %s", folder);
		fprintf(table, "%-24s %10s %14s %14s %14s %10s  %s\n", "layer", "ms", "smallest", "largest", "average", "NaN or inf", "reads");
		try
		{
			for (int i = 0; i <= size(); i++)
			{
				char file[64];
				snprintf(file, sizeof(file), "%s", name(i));
				for (char *c = file; *c; c++) if (!isalnum((unsigned char)*c) && *c != '-') *c = '_';
				std::string from;
				for (int k : nodes[i].reads) from += (from.empty() ? "" : ", ") + std::string(name(k));
				if (versions(i) > 1) from += "  [" + std::string(versionName(i)) + "]";
				if (!enabled(i)) from += "  (off)";
				const smartStats s = nodes[source(i)].layer->measure();
				const smartDetail::NumberText time("%10.4f", i == 0 ? 0.0f : milliseconds(i));
				if (isNumber(i)) fprintf(table, "%02d_%-21s %s %s %s %s %10lld  %s\n", i, file, time.text, smartDetail::NumberText("%14.6g", s.low).text, smartDetail::NumberText("%14.6g", s.high).text, smartDetail::NumberText("%14.6g", s.mean).text, (long long)s.bad, from.c_str());
				else fprintf(table, "%02d_%-21s %s %14s %14s %14s %10s  %s\n", i, file, time.text, nodes[source(i)].layer->typeName, "", "", "", from.c_str());
				snprintf(path, sizeof(path), "%s/%02d_%s.png", folder, i, file);
				if (isPicture(i)) smartSave(flat(picture(i)), path);
				else if (isNumber(i)) smartSave(flat(numbers(i)), path, low == low ? low : (float)s.low, high == high ? high : (float)s.high, colors);
			}
		}
		catch (...) { fclose(table); throw; }
		if (fclose(table) != 0) smartFail("cannot write to the folder %s", folder);
	}

private:
	float between(int first, int end) const { return smartDetail::Mark::milliseconds(nodes[first].after < 0 ? *nodes[first].begin.mark : *nodes[nodes[first].after].end.mark, *nodes[end].end.mark); }
	template <typename U> static smartMemory<U> flat(smartMemory<U> data) { return data.sizeZ() * data.sizeW() > 1 ? smartTiles(data) : std::move(data); }
	static void smartFill(smartMemory<uchar4> &picture, uchar4 color) { picture = std::vector<uchar4>((size_t)picture.size(), color); }
	template <typename U> static void thumbnail(smartMemory<U> data, const smartMemory<uchar4> &all, const smartDetail::Overview &places, int i, smartDetail::Range range)
	{
		smartMemory<U> tiles = flat(std::move(data)), here;
		const smartMemory<U> *shown = &tiles;
		if (tiles.device() != all.device()) { smartOnDevice on(all.device()); here = tiles; shown = &here; }
		smartSize w = places.w - smartDetail::Overview::GAP, h = places.h - smartDetail::Overview::TITLE - smartDetail::Overview::GAP;
		if (w < 1 || h < 1) return;
		const double shape = (double)shown->sizeX() / (double)shown->sizeY();
		if (shape < 20 && shape > 0.05) { if (w > h * shape) w = (smartSize)(h * shape + 0.5); else h = (smartSize)(w / shape + 0.5); } // long rows fill their place
		if (w < 1) w = 1;
		if (h < 1) h = 1;
		smartLaunch(smartDetail::thumbnailKernel<U>, smartShape(w, h), *shown, all, places.x(i), places.y(i) + smartDetail::Overview::TITLE, w, h, range, smartHeat);
	}
};

SMART_END
