// Finds the outlines of moving cells in a noisy camera picture, live, and lets you look inside every stage.
//
//     pipelineExample                  opens the window. the keys are printed when it starts
//     pipelineExample 60 snapshots     runs 60 frames without a window and saves all layers to a folder,
//                                     with a picture of the whole process
#include "smartCuda_lib/smartCuda_window.h"

// a made-up camera: soft bright cells drifting around, with a lot of noise
smartCompute camera(smartView<float, smartWrite> picture, int frame)
{
	smartSize i = smartX(), j = smartY();
	if (i >= picture.sizeX() || j >= picture.sizeY()) return;
	float value = 0.15f;
	for (int c = 0; c < 12; c++)
	{
		float x = picture.sizeX() * (0.5f + 0.42f * sinf(c * 2.4f + frame * 0.004f * (1 + c % 3)));
		float y = picture.sizeY() * (0.5f + 0.42f * cosf(c * 1.7f + frame * 0.005f * (1 + c % 4)));
		float r = 22 + 5 * (c % 5), d = sqrtf((i - x) * (i - x) + (j - y) * (j - y));
		value += (0.35f + 0.03f * c) / (1 + expf((d - r) * 0.5f));
	}
	unsigned int n = (unsigned int)i * 73856093u ^ (unsigned int)j * 19349663u ^ (unsigned int)frame * 83492791u; // noise
	n = (n ^ (n >> 13)) * 1274126177u;
	n ^= n >> 16;
	picture(i, j) = value + 0.3f * ((n & 65535) / 65535.0f - 0.5f);
}

// the average of the pixels around each pixel
smartCompute blur(smartView<float> in, smartView<float, smartWrite> out, int radius)
{
	smartSize i = smartX(), j = smartY();
	if (i >= in.sizeX() || j >= in.sizeY()) return;
	float sum = 0;
	int count = 0;
	for (smartSize y = j - radius; y <= j + radius; y++)
		for (smartSize x = i - radius; x <= i + radius; x++)
			if (x >= 0 && y >= 0 && x < in.sizeX() && y < in.sizeY()) { sum += in(x, y); count++; }
	out(i, j) = sum / count;
}

// the middle one of the pixels around each pixel. outlines stay sharper than with the average
smartCompute median(smartView<float> in, smartView<float, smartWrite> out, int radius)
{
	smartSize i = smartX(), j = smartY();
	if (i >= in.sizeX() || j >= in.sizeY()) return;
	int count = 0;
	for (smartSize y = j - radius; y <= j + radius; y++)
		for (smartSize x = i - radius; x <= i + radius; x++)
			if (x >= 0 && y >= 0 && x < in.sizeX() && y < in.sizeY()) count++;
	float low = -1, high = 2; // halve the range until it is found: no sorting, and no memory for it
	for (int step = 0; step < 12; step++)
	{
		const float middle = (low + high) / 2;
		int below = 0;
		for (smartSize y = j - radius; y <= j + radius; y++)
			for (smartSize x = i - radius; x <= i + radius; x++)
				if (x >= 0 && y >= 0 && x < in.sizeX() && y < in.sizeY() && in(x, y) < middle) below++;
		if (2 * below > count) high = middle; else low = middle;
	}
	out(i, j) = (low + high) / 2;
}

// how quickly the picture changes at each pixel
smartCompute edges(smartView<float> in, smartView<float, smartWrite> out)
{
	smartSize i = smartX(), j = smartY();
	if (i >= in.sizeX() || j >= in.sizeY()) return;
	if (i < 1 || j < 1 || i >= in.sizeX() - 1 || j >= in.sizeY() - 1) { out(i, j) = 0; return; }
	float dx = in(i + 1, j - 1) + 2 * in(i + 1, j) + in(i + 1, j + 1) - in(i - 1, j - 1) - 2 * in(i - 1, j) - in(i - 1, j + 1);
	float dy = in(i - 1, j + 1) + 2 * in(i, j + 1) + in(i + 1, j + 1) - in(i - 1, j - 1) - 2 * in(i, j - 1) - in(i + 1, j - 1);
	out(i, j) = sqrtf(dx * dx + dy * dy);
}

smartCompute threshold(smartView<float> in, smartView<float, smartWrite> out, float level)
{
	smartSize i = smartX(), j = smartY();
	if (i < in.sizeX() && j < in.sizeY()) out(i, j) = in(i, j) > level ? 1 : 0;
}

int main(int argc, char **argv)
try
{
	const int frames = argc > 1 ? atoi(argv[1]) : 0; // 0: until the window is closed
	auto picture = smartOwn<float>(640, 480);

	smartPipeline<float> p;
	auto radius = p.knob("radius", 3, 0, 12); // the arrow keys turn it
	auto level = p.knob("level", 0.22f, 0, 1);
	p.add("blur", blur, radius);
	p.addVersion("blur", "median", median, radius); // V switches between them
	p.add("smoother", blur, 2);
	p.add("edges", edges);
	p.add("outline", threshold, level);

	if (frames > 0)
	{
		for (int frame = 0; frame < frames; frame++)
		{
			smartLaunch(camera, picture.shape(), picture, frame);
			p.run(picture);
		}
		const std::string folder = argc > 2 ? argv[2] : "snapshots";
		p.save(folder.c_str());
		smartSave(p, (folder + "/process.png").c_str());
		return 0;
	}

	printf("drag the mouse   moves the divider between the input and the layer\n"
		"left and right   another layer\n"
		"space            divider, or the layer on top of the input\n"
		"A                all layers at once\n"
		"W                the whole process as boxes and arrows. a click on a box shows it alone\n"
		"D                switches the layer off and on\n"
		"up and down      turn a knob, faster with shift. tab: the next knob. R: back to its start\n"
		"V                another version of the layer: blur, or median\n"
		"K                keeps the settings, and compares them with the ones you try next\n"
		"S                saves pictures of all layers\n"
		"P                pauses\n"
		"Escape           closes the window\n");
	smartWindow window(960, 720, "Smart CUDA pipeline");
	smartPage page;
	page[0].pipeline(p);
	bool paused = false, whole = false;
	for (int frame = 0; window.isOpen();)
	{
		if (window.pressed(GLFW_KEY_P)) paused = !paused;
		if (window.pressed(GLFW_KEY_W)) whole = !whole;
		if (!paused) smartLaunch(camera, picture.shape(), picture, frame++);
		p.run(picture);
		if (whole) { window.label(""); window.show(page); }
		else window.show(p);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
