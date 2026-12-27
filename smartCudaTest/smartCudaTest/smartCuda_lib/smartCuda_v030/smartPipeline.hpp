/*
 *  SMART CUDA 0.3.0: a chain of your own functions
 *
 *      __global__ void blur(smartView<const float> in, smartView<float> out, int radius);
 *
 *      smartPipeline<float> p;
 *      p.add("blur", blur, 3);     // a kernel, and its extra arguments
 *      p.add("edges", edges);
 *      p.run(image);               // returns the result, borrowed
 *      p.layer("blur");            // the output of any stage
 *      p.save("snapshots");        // every layer as a picture, and a table of their values
 *
 *  The pipeline owns the memory between the stages and uses it again for the next run.
 */

#pragma once

#include "smartImage.hpp"
#include <cctype>
#include <tuple>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

namespace smartDetail
{
	// an extra argument, kept until the stage runs. memory is borrowed: it must live as long as the pipeline
	template <typename A> A hold(const A &value) { return value; }
	template <typename T, int location> smartMemory<T, location> hold(const smartMemory<T, location> &memory) { return memory.borrow(); }

	template <typename T> struct Step
	{
		virtual ~Step() {}
		virtual void run(const smartMemory<T> &in, smartMemory<T> &out) = 0;
	};

	template <typename T, typename Kernel, typename... Held>
	struct KernelStep : Step<T>
	{
		Kernel kernel;
		std::tuple<Held...> held;
		KernelStep(Kernel k, Held &&...h) : kernel(k), held(std::move(h)...) {}
		void run(const smartMemory<T> &in, smartMemory<T> &out) override
		{
			std::apply([&](const Held &...h) { smartLaunch(kernel, in.shape(), in, out, h...); }, held);
		}
	};

	template <typename T, typename Function>
	struct FunctionStep : Step<T>
	{
		Function function;
		explicit FunctionStep(Function f) : function(std::move(f)) {}
		void run(const smartMemory<T> &in, smartMemory<T> &out) override { function(in, out); }
	};
}

template <typename T>
class smartPipeline
{
	struct Stage
	{
		char name[64];
		smartDetail::Step<T> *step;
		bool enabled;
	};
	std::vector<Stage> stages;
	std::vector<smartMemory<T>> layers; // 0 is the input, borrowed or taken over, then one for each stage
	smartMemory<T> copied;              // for input that has to be copied, for example from the CPU
	std::vector<cudaEvent_t> marks;     // before the first stage, then after each stage
	smartSize shape[4] = {0, 0, 0, 0};
	int device = 0;
	bool ran = false;

	void forget()
	{
		for (cudaEvent_t mark : marks) cudaEventDestroy(mark);
		marks.clear();
		layers.clear();
		ran = false;
	}

	void addStep(const char *name, smartDetail::Step<T> *step)
	{
		Stage stage;
		snprintf(stage.name, sizeof(stage.name), "%s", name);
		stage.step = step;
		stage.enabled = true;
		stages.push_back(stage);
		forget();
	}

	void prepare(smartSize x, smartSize y, smartSize z, smartSize w)
	{
		if (!layers.empty() && shape[0] == x && shape[1] == y && shape[2] == z && shape[3] == w && device == smartCurrentDevice()) return;
		forget();
		shape[0] = x; shape[1] = y; shape[2] = z; shape[3] = w;
		device = smartCurrentDevice();
		for (size_t i = 0; i <= stages.size(); i++)
		{
			if (i == 0) layers.push_back(smartMemory<T>());
			else layers.push_back(smartOwn<T>(x, y, z, w));
			cudaEvent_t mark;
			smartCheck(cudaEventCreate(&mark), "preparing the timing");
			marks.push_back(mark);
		}
	}

	int find(const char *name) const
	{
		for (size_t i = 0; i < stages.size(); i++)
			if (strcmp(stages[i].name, name) == 0) return (int)i + 1;
		if (strcmp(name, "input") == 0) return 0;
		smartFail("this pipeline has no stage called %s", name);
	}
	void checkLayer(int i) const
	{
		if (i < 0 || i > (int)stages.size()) smartFail("this pipeline has layers 0 to %d, not %d", (int)stages.size(), i);
		if (!ran) smartFail("run the pipeline first");
	}

public:
	smartPipeline() {}
	~smartPipeline()
	{
		forget();
		for (Stage &stage : stages) delete stage.step;
	}
	smartPipeline(const smartPipeline &) = delete;
	smartPipeline &operator=(const smartPipeline &) = delete;

	// adds a kernel that reads its first parameter and writes its second. extra arguments follow.
	// it runs once for each element: smartX(), smartY() and smartZ() are the position
	template <typename... P, typename... A>
	void add(const char *name, void (*kernel)(P...), const A &...arguments)
	{
		static_assert(sizeof...(P) == sizeof...(A) + 2, "Smart CUDA: a stage needs a kernel with an input, an output, and one parameter for each extra argument");
		static_assert((!std::is_reference<P>::value && ...), "Smart CUDA: this is not a kernel. write a normal function as a lambda");
		addStep(name, new smartDetail::KernelStep<T, void (*)(P...), decltype(smartDetail::hold(arguments))...>(kernel, smartDetail::hold(arguments)...));
	}
	// adds any other function, for example with several kernels or Thrust:
	//     p.add("sort", [](const smartMemory<float> &in, smartMemory<float> &out) { ... });
	template <typename Function, typename = typename std::enable_if<!std::is_pointer<typename std::decay<Function>::type>::value>::type>
	void add(const char *name, Function function)
	{
		addStep(name, new smartDetail::FunctionStep<T, Function>(std::move(function)));
	}

	// a stage that is switched off passes its input on
	void enable(const char *name, bool on = true)
	{
		int i = find(name);
		if (i == 0) smartFail("the input cannot be switched off");
		stages[i - 1].enabled = on;
	}
	bool enabled(int i) const { return i <= 0 || i > (int)stages.size() || stages[i - 1].enabled; }

	// runs all stages, on the GPU that holds the input, or on the current one for CPU memory.
	// GPU memory is borrowed, not copied: keep it alive and unchanged for as long as you look at layer(0).
	// the result is borrowed too: it is valid until the next run
	template <typename U, int location>
	smartMemory<T> run(const smartMemory<U, location> &input)
	{
		smartOnDevice on(location == smartDevice ? input.device() : smartCurrentDevice());
		if constexpr (location == smartDevice && std::is_same<U, T>::value)
			if (!mine(input)) return start(input.borrow());
		if (mine(input)) return start(copyOf(input)); // the next line could free or overwrite it

		if (copied.sizeX() != input.sizeX() || copied.sizeY() != input.sizeY() || copied.sizeZ() != input.sizeZ() ||
			copied.sizeW() != input.sizeW() || copied.device() != smartCurrentDevice())
		{
			auto fresh = copyOf(input);
			swap(copied, fresh);
		}
		else copied = input;
		return start(copied.borrow());
	}
	// a temporary input is taken over by the pipeline
	smartMemory<T> run(smartMemory<T> &&input)
	{
		smartOnDevice on(input.device());
		return start(mine(input) ? copyOf(input) : std::move(input));
	}

private:
	// is this memory part of the pipeline, for example an earlier result?
	template <typename U, int location>
	bool mine(const smartMemory<U, location> &input) const
	{
		auto overlaps = [&](const smartMemory<T> &m) {
			return m.data() != NULL && (const char *)input.data() < (const char *)(m.data() + m.size()) && (const char *)m.data() < (const char *)(input.data() + input.size());
		};
		if (overlaps(copied)) return true;
		for (size_t i = 0; i < layers.size(); i++)
			if (layers[i].owns() && overlaps(layers[i])) return true;
		return false;
	}
	template <typename U, int location>
	static smartMemory<T> copyOf(const smartMemory<U, location> &input)
	{
		auto copy = smartOwn<T>(input.sizeX(), input.sizeY(), input.sizeZ(), input.sizeW());
		copy = input;
		return copy;
	}

	smartMemory<T> start(smartMemory<T> input)
	{
		if (input.size() == 0) smartFail("there is no input to run");
		ran = false;
		prepare(input.sizeX(), input.sizeY(), input.sizeZ(), input.sizeW());
		swap(layers[0], input);
		cudaEventRecord(marks[0]);
		int from = 0;
		for (size_t i = 0; i < stages.size(); i++)
		{
			if (stages[i].enabled)
			{
				try { stages[i].step->run(layers[from], layers[i + 1]); }
				catch (const smartError &e) { smartFail("stage %s: %s", stages[i].name, e.what() + strlen("Smart CUDA: ")); }
				from = (int)i + 1;
			}
			cudaEventRecord(marks[i + 1]);
		}
		smartCheck(cudaGetLastError(), "running the pipeline");
		ran = true;
		return layers[from].borrow();
	}

public:
	int size() const { return (int)stages.size(); } // number of stages. layers go from 0, the input, to size()
	const char *name(int i) const { return i == 0 ? "input" : i > 0 && i <= (int)stages.size() ? stages[i - 1].name : "?"; }

	// the output of a stage, borrowed. the same as the layer before, if the stage is switched off
	smartMemory<T> layer(int i) const
	{
		checkLayer(i);
		while (!enabled(i)) i--;
		return layers[i].borrow();
	}
	smartMemory<T> layer(const char *name) const { return layer(find(name)); }

	// how long a stage took in the last run, on the GPU. 0 is the whole pipeline. waits for the stage
	float milliseconds(int i = 0) const
	{
		checkLayer(i);
		cudaEvent_t first = marks[i == 0 ? 0 : i - 1], last = i == 0 ? marks.back() : marks[i];
		float result = 0;
		smartCheck(cudaEventSynchronize(last), "work on the GPU");
		smartCheck(cudaEventElapsedTime(&result, first, last), "timing a stage");
		return result;
	}

	// writes every layer of the last run to a folder: 00_input.png, 01_blur.png..., and layers.txt with their values.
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
		snprintf(path, sizeof(path), "%s/layers.txt", folder);
		FILE *table = fopen(path, "w");
		if (table == NULL) smartFail("cannot write to the folder %s", folder);
		fprintf(table, "%-24s %10s %14s %14s %14s %10s\n", "layer", "ms", "smallest", "largest", "average", "NaN or inf");
		try
		{
			for (int i = 0; i <= size(); i++)
			{
				char file[64];
				snprintf(file, sizeof(file), "%s", name(i));
				for (char *c = file; *c; c++) if (!isalnum((unsigned char)*c) && *c != '-') *c = '_';
				smartMemory<T> data = layer(i);
				smartStats s = smartMeasure(data);
				fprintf(table, "%02d_%-21s %10.4f %14.6g %14.6g %14.6g %10lld%s\n", i, file, i == 0 ? 0.0f : milliseconds(i), s.low, s.high, s.mean, s.bad, enabled(i) ? "" : "  (off)");
				snprintf(path, sizeof(path), "%s/%02d_%s.png", folder, i, file);
				smartSave(data, path, low == low ? low : (float)s.low, high == high ? high : (float)s.high, colors);
			}
		}
		catch (...) { fclose(table); throw; }
		if (fclose(table) != 0) smartFail("cannot write to the folder %s", folder);
	}
};
