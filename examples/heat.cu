// Heat spreading through a metal plate, live, with how warm it is along the middle. Hold the left mouse button to heat it yourself.
// The right button moves the map, and scrolling zooms.
//
//     heatExample                      opens the window. Escape closes it
//     heatExample 300 picture.png      runs 300 frames without a window and saves the last one
//     heatExample 300 film.mp4         records them all as a film of 10 seconds. needs ffmpeg
#include "smartCuda_lib/smartCuda_window.h"

// each cell moves towards the average of its neighbours. the edges stay cold
smartCompute spread(smartView<float> now, smartView<float, smartWrite> next)
{
	smartSize i = smartX(), j = smartY();
	if (i < 1 || j < 1 || i >= now.sizeX() - 1 || j >= now.sizeY() - 1) return;
	float neighbours = now(i - 1, j) + now(i + 1, j) + now(i, j - 1) + now(i, j + 1);
	next(i, j) = (now(i, j) + 0.24f * (neighbours - 4 * now(i, j))) * 0.9999f;
}

// a round flame
smartCompute heat(smartView<float, smartWrite> plate, float x, float y, float radius)
{
	smartSize i = smartX(), j = smartY();
	if (i < 1 || j < 1 || i >= plate.sizeX() - 1 || j >= plate.sizeY() - 1) return;
	if ((i - x) * (i - x) + (j - y) * (j - y) < radius * radius) plate(i, j) = 1;
}

int main(int argc, char **argv)
try
{
	const int n = 512;
	const int frames = argc > 1 ? atoi(argv[1]) : 0; // 0: until the window is closed

	smartWindow window(1300, 720, "Smart CUDA heat", frames == 0);
	auto now = smartOwn<float>(n, n);
	auto next = smartOwn<float>(n, n);
	smartPage page(2, 1);
	page[0].title("The plate").image(now, "heat", smartHeat, 0, 1);
	page[1].title("Along the middle").axes("place", "heat").rangeY(0, 1).line(now.slice(n / 2, 1), "middle");

	const std::string file = argc > 2 ? argv[2] : "";
	const bool filmed = file.size() > 4 && file.substr(file.size() - 4) == ".mp4";
	smartFilm film(file, 1300, 720);

	for (int frame = 0; window.isOpen() && (frames == 0 || frame < frames); frame++)
	{
		float angle = frame * 0.02f; // two flames, circling
		smartLaunch(heat, now.shape(), now, n / 2 + 150 * cosf(angle), n / 2 + 150 * sinf(angle), 12);
		smartLaunch(heat, now.shape(), now, n / 2 - 80 * cosf(angle * 1.7f), n / 2 + 80 * sinf(angle * 1.7f), 8);

		smartSize i, j;
		if (page[0].mouse(i, j)) smartLaunch(heat, now.shape(), now, i, j, 15);

		for (int step = 0; step < 20; step++)
		{
			smartLaunch(spread, now.shape(), now, next);
			page.update(now, next); // swaps them, and the page shows the new one
		}
		if (filmed) film.add(page);
		window.show(page);
	}
	if (filmed) film.finish();
	else if (argc > 2) smartSave(page, argv[2], 1300, 720);
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
