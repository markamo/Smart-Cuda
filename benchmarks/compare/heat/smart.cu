#include "smartCuda_lib/smartCuda_030.h"

smartCompute spread(smartView<float> now, smartView<float, smartWrite> next)
{
	smartSize i = smartX(), j = smartY();
	if (i < 1 || j < 1 || i >= now.sizeX() - 1 || j >= now.sizeY() - 1) return;
	next(i, j) = 0.25f * (now(i - 1, j) + now(i + 1, j) + now(i, j - 1) + now(i, j + 1));
}

std::vector<float> run(std::vector<float> plate, int w, int h, int steps)
{
	auto now = smartOwn<float>(w, h), next = smartOwn<float>(w, h);
	now = plate;
	next = now; // the edge
	for (int s = 0; s < steps; s++)
	{
		smartLaunch(spread, now.shape(), now, next);
		swap(now, next);
	}
	return now.toVector();
}
