// Saves a simulation of waves while it runs, and plays it back: forwards, backwards, or step by step, without computing it again.
//
//     recordExample                    records 500 steps to waves.npy in this folder (131 MB), and plays them
//     recordExample waves.npy          plays a file: one of these, or 2D steps of float from np.save
//     recordExample check file.npy     records, reads it back, and compares. removes the file
//     recordExample benchmark folder   how much does saving slow the simulation down? needs 400 MB there for a moment
#include "smartCuda_lib/smartCuda_record.h"
#include "smartCuda_lib/smartCuda_window.h"

// the next height of the water, from the last two
smartCompute wave(smartView<float> before, smartView<float> now, smartView<float, smartWrite> next, int step)
{
	const smartSize i = smartX(), j = smartY(), w = now.sizeX(), h = now.sizeY();
	if (i >= w || j >= h) return;
	if (i == 0 || j == 0 || i == w - 1 || j == h - 1) { next(i, j) = 0; return; }
	next(i, j) = (2 * now(i, j) - before(i, j) + 0.25f * (now(i - 1, j) + now(i + 1, j) + now(i, j - 1) + now(i, j + 1) - 4 * now(i, j))) * 0.9995f;
	const float x = i - w * (0.5f + 0.3f * cosf(step * 0.004f)), y = j - h * (0.5f + 0.3f * sinf(step * 0.004f)); // a stone on a string
	if (x * x + y * y < 16) next(i, j) = sinf(step * 0.15f);
}

struct Water
{
	smartMemory<float> before, now, next;
	int step = 0;
	Water(int w, int h) : before(smartOwn<float>(w, h)), now(smartOwn<float>(w, h)), next(smartOwn<float>(w, h)) {}
	void run(int steps)
	{
		for (int s = 0; s < steps; s++)
		{
			smartLaunch(wave, now.shape(), before, now, next, step++);
			swap(before, now);
			swap(now, next);
		}
	}
};

static int check(const char *path)
{
	Water water(256, 256);
	smartRecorder record(path);
	std::vector<std::vector<float>> right;
	for (int k = 0; k < 40; k++) { water.run(10); record.add(water.now); right.push_back(water.now.toVector()); }
	record.finish();
	bool good = true;
	{
		smartRecording<float> saved(path);
		good = saved.size() == 40;
		for (int k = 0; good && k < 40; k++) good = saved.step(k).toVector() == right[k];
	}
	remove(path);
	printf(good ? "all 40 saved steps are right\n" : "WRONG: the file is not what was computed\n");
	return good ? 0 : 1;
}

static int benchmark(const std::string &folder)
{
	const int n = 1024, saves = 100, steps = 100; // 100 times 4 MB
	const std::string path = folder + "/benchmark.npy";
	auto time = [&](const char *what, auto save, auto finish, double without)
	{
		Water water(n, n);
		water.run(steps);
		smartTimer timer;
		for (int k = 0; k < saves; k++) { water.run(steps); save(water.now); }
		const double simulation = timer.milliseconds();
		finish();
		const double all = timer.milliseconds();
		printf("%-34s %7.0f ms for the simulation", what, simulation);
		if (without > 0) printf(" (%+.0f %%), %.0f ms until all is saved", 100 * (simulation / without - 1), all);
		printf("\n");
		return simulation;
	};
	const double without = time("without saving", [](const smartMemory<float> &) {}, [] {}, 0);
	{
		FILE *f = fopen(path.c_str(), "wb");
		if (f == NULL) smartFail("cannot write %s", path.c_str());
		time("toVector() and fwrite()", [&](const smartMemory<float> &a) { const std::vector<float> v = a.toVector(); if (fwrite(v.data(), 4, v.size(), f) != v.size()) smartFail("the disk is full"); }, [&] { fclose(f); }, without);
	}
	remove(path.c_str()); // overwriting a large file takes long, and is not what we measure
	for (int queue : {4, 16})
	{
		smartRecorder record(path, smartWaitIfFull, queue);
		time(queue == 4 ? "smartRecorder" : "smartRecorder, a queue of 16", [&](const smartMemory<float> &a) { record.add(a); }, [&] { record.finish(); }, without);
		remove(path.c_str());
	}
	return 0;
}

int main(int argc, char **argv)
try
{
	const std::string first = argc > 1 ? argv[1] : "";
	if (first == "check" && argc > 2) return check(argv[2]);
	if (first == "benchmark" && argc > 2) return benchmark(argv[2]);

	const std::string path = first == "" ? "waves.npy" : first;
	if (first == "")
	{
		Water water(256, 256);
		smartRecorder record(path);
		for (int k = 0; k < 500; k++) { water.run(4); record.add(water.now); }
		record.finish();
		printf("saved %lld steps to %s\n", record.size(), path.c_str());
	}

	smartRecording<float> saved(path);
	if (saved.size() == 0) smartFail("%s has no steps", path.c_str());
	smartPage page(2, 1);
	const smartMemory<float> seen = saved.step(0); // each step is read into this memory
	page[0].image(seen, "height", smartHeat, -0.5f, 0.5f);
	page[1].title("Along the middle").line(seen.slice(saved.sizeY() / 2, 1), "height").rangeY(-1, 1);
	printf("space: stop and go. B: backwards. left and right: one step\n");

	smartWindow window(1300, 720, "Smart CUDA recording");
	long long k = 0;
	int direction = 1;
	bool paused = false;
	while (window.isOpen())
	{
		if (window.pressed(GLFW_KEY_SPACE)) paused = !paused;
		if (window.pressed('B')) direction = -direction;
		long long move = paused ? 0 : direction;
		if (window.pressed(GLFW_KEY_RIGHT)) { paused = true; move = 1; }
		if (window.pressed(GLFW_KEY_LEFT)) { paused = true; move = -1; }
		k = (k + move + saved.size()) % saved.size();
		saved.step(k); // the page follows
		char text[100];
		snprintf(text, sizeof(text), "Step %lld of %lld", k + 1, saved.size());
		page[0].title(text);
		window.show(page);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
