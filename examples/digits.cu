// Draw a digit with the mouse, and watch a small neural network recognize it, layer by layer.
//
//     digitsExample                      live. hold the left mouse button to draw. C or space clears, 0 to 9 draw an example, Escape closes
//     digitsExample picture.png          draws a 3 and saves the window
//     digitsExample check                draws all ten digits and checks the answers
//     digitsExample check images labels  the 10 000 test digits of MNIST: t10k-images-idx3-ubyte and t10k-labels-idx1-ubyte
//
// The network learned from handwritten digits with PyTorch: see digits_train.py. Here it only answers. It has 11 274 numbers.
// It always chooses one of the ten digits, also when you draw a house: that is a 0, "100 % sure".
#include "smartCuda_lib/smartCuda_window.h"
#include "digits_weights.h"
#include <algorithm>
#include <string>

typedef smartMemory<float> Layer;

// ---- the stages of the network. each output shape is chosen in addNetwork

// every feature looks for its own pattern of 5 x 5, everywhere in the picture and in all layers of the input
smartCompute findPatterns(smartView<const float> in, smartView<float> out, smartView<const float> weights, smartView<const float> bias)
{
	const smartSize x = smartX(), y = smartY(), feature = smartZ();
	if (x >= out.sizeX() || y >= out.sizeY() || feature >= out.sizeZ()) return;
	float sum = bias[feature];
	for (smartSize c = 0; c < in.sizeZ(); c++)
		for (int j = 0; j < 5; j++)
			for (int i = 0; i < 5; i++)
			{
				const smartSize px = x + i - 2, py = y + j - 2;
				if (px >= 0 && py >= 0 && px < in.sizeX() && py < in.sizeY()) sum += weights(i, j, c, feature) * in(px, py, c);
			}
	out(x, y, feature) = sum > 0 ? sum : 0;
}

// keeps the largest of 2 x 2: half the size, and it matters less where exactly something is
smartCompute shrink(smartView<const float> in, smartView<float> out)
{
	const smartSize x = smartX(), y = smartY(), feature = smartZ();
	if (x >= out.sizeX() || y >= out.sizeY() || feature >= out.sizeZ()) return;
	const float a = fmaxf(in(2 * x, 2 * y, feature), in(2 * x + 1, 2 * y, feature)), b = fmaxf(in(2 * x, 2 * y + 1, feature), in(2 * x + 1, 2 * y + 1, feature));
	out(x, y, feature) = fmaxf(a, b);
}

// each digit adds up everything that was found, with weights of its own
smartCompute addUp(smartView<const float> in, smartView<float> out, smartView<const float> weights, smartView<const float> bias)
{
	const smartSize digit = smartX();
	if (digit >= out.size()) return;
	float sum = bias[digit];
	for (smartSize k = 0; k < in.size(); k++) sum += weights(k, digit) * in[k];
	out[digit] = sum;
}

// any numbers become chances that add up to 1
smartCompute chances(smartView<const float> in, smartView<float> out)
{
	const smartSize digit = smartX();
	if (digit >= out.size()) return;
	float sum = 0;
	for (smartSize k = 0; k < in.size(); k++) sum += expf(in[k] - in[digit]);
	out[digit] = 1 / sum;
}

struct Weights
{
	Layer first, firstBias_, second, secondBias_, answer, answerBias_;
	Weights()
	{
		first = smartOwn<float>(5, 5, 1, 8);       first = firstWeights;
		second = smartOwn<float>(5, 5, 8, 16);     second = secondWeights;
		answer = smartOwn<float>(7 * 7 * 16, 10);  answer = answerWeights;
		firstBias_ = firstBias; secondBias_ = secondBias; answerBias_ = answerBias;
	}
};

static void addNetwork(smartPipeline<float> &p, const Weights &w)
{
	p.add("lines", {28, 28, 8}, findPatterns, w.first, w.firstBias_);
	p.add("lines, smaller", {14, 14, 0}, shrink);                       // 0: the same as the layer before
	p.add("shapes", {14, 14, 16}, findPatterns, w.second, w.secondBias_);
	p.add("shapes, smaller", {7, 7, 0}, shrink);
	p.add("points", {10, 1, 1}, addUp, w.answer, w.answerBias_);
	p.add("chances", chances);
}

// ---- the drawing

enum { PAPER = 280 };

// the network learned from digits of 20 x 20 with their weight in the middle of 28 x 28, so a drawing has to look like that too
static void center(const Layer &paper, Layer &small)
{
	const smartSize w = paper.sizeX(), h = paper.sizeY();
	auto sums = smartOwn<float>(w + h);     // the ink in each column, then in each row
	smartFor(i, w + h, paper, sums)
	{
		const smartSize w = paper.sizeX(), h = paper.sizeY();
		float sum = 0;
		if (i < w) for (smartSize j = 0; j < h; j++) sum += paper(i, j);
		else for (smartSize k = 0; k < w; k++) sum += paper(k, i - w);
		sums[i] = sum;
	};
	const std::vector<float> ink = sums.toVector();
	float first[2] = {1e9f, 1e9f}, last[2] = {-1, -1}, middle[2] = {0, 0}, all = 0;
	for (smartSize i = 0; i < w + h; i++)
	{
		const int d = i < w ? 0 : 1;
		const float at = (float)(d == 0 ? i : i - w);
		if (ink[i] > 0.5f) { first[d] = fminf(first[d], at); last[d] = fmaxf(last[d], at); }
		middle[d] += ink[i] * at;
		if (d == 0) all += ink[i];
	}
	const float size = fmaxf(fmaxf(last[0] - first[0], last[1] - first[1]) + 1, 40); // a dot stays small
	const float scale = size / 20, x0 = all > 0 ? middle[0] / all : 0, y0 = all > 0 ? middle[1] / all : 0;
	const bool empty = all <= 0;
	smartFor2D(i, j, 28, 28, paper, small)
	{
		const int samples = 12; // in each direction
		float sum = 0;
		for (int b = 0; b < samples && !empty; b++)
			for (int a = 0; a < samples; a++)
			{
				const smartSize x = (smartSize)floorf(x0 + (i - 14 + (a + 0.5f) / samples) * scale + 0.5f), y = (smartSize)floorf(y0 + (j - 14 + (b + 0.5f) / samples) * scale + 0.5f);
				if (x >= 0 && y >= 0 && x < paper.sizeX() && y < paper.sizeY()) sum += paper(x, y);
			}
		small(i, j) = sum / (samples * samples);
	};
}

// a line with round ends, from one place on the paper to another
static void drawLine(Layer &paper, float x0, float y0, float x1, float y1, float thick = 11)
{
	smartFor2D(i, j, PAPER, PAPER, paper)
	{
		const float dx = x1 - x0, dy = y1 - y0, length = dx * dx + dy * dy;
		float along = length > 0 ? ((i - x0) * dx + (j - y0) * dy) / length : 0;
		along = along < 0 ? 0 : along > 1 ? 1 : along;
		const float ax = i - x0 - along * dx, ay = j - y0 - along * dy;
		const float ink = thick + 0.5f - sqrtf(ax * ax + ay * ay);
		paper(i, j) = fmaxf(paper(i, j), ink < 0 ? 0 : ink > 1 ? 1 : ink);
	};
}

static void clear(Layer &paper) { smartFor(i, paper.size(), paper) { paper[i] = 0; }; }

// the ten digits as lines, in a box of 100 x 160
static void drawExample(Layer &paper, int digit)
{
	static const std::vector<std::vector<float>> lines[10] = {
		{{50, 0, 15, 25, 0, 80, 15, 135, 50, 160, 85, 135, 100, 80, 85, 25, 50, 0}},
		{{25, 25, 55, 0, 55, 160}},
		{{5, 35, 25, 5, 60, 0, 90, 20, 90, 55, 60, 95, 5, 160, 100, 160}},
		{{5, 15, 40, 0, 80, 10, 90, 40, 70, 70, 40, 77, 75, 85, 97, 115, 80, 150, 40, 160, 0, 145}},
		{{65, 0, 0, 105, 100, 105}, {75, 55, 72, 160}},
		{{90, 0, 20, 0, 12, 70, 50, 60, 85, 75, 97, 110, 80, 148, 45, 160, 5, 145}},
		{{75, 0, 35, 40, 8, 95, 15, 140, 50, 160, 85, 140, 90, 105, 60, 82, 25, 95, 12, 120}},
		{{0, 5, 95, 0, 65, 70, 40, 160}},
		{{50, 75, 15, 50, 18, 15, 50, 0, 82, 15, 85, 50, 50, 75, 10, 105, 12, 145, 50, 160, 88, 145, 90, 105, 50, 75}},
		{{88, 45, 60, 75, 20, 65, 10, 30, 35, 2, 70, 5, 88, 45, 82, 100, 65, 160}}};
	clear(paper);
	for (const std::vector<float> &line : lines[digit])
		for (size_t k = 0; k + 3 < line.size(); k += 2) drawLine(paper, 85 + line[k], 60 + line[k + 1], 85 + line[k + 2], 60 + line[k + 3]);
}

// ---- the picture

enum { WIDE = 1200, HIGH = 680 };

smartAnywhere uchar4 heat(float v) // black, purple, orange, yellow
{
	v = v < 0 ? 0 : v > 1 ? 1 : v;
	return make_uchar4((unsigned char)(255 * fminf(1, 1.9f * v)), (unsigned char)(255 * v * v), (unsigned char)(255 * (v < 0.4f ? 1.2f * v : fmaxf(0.0f, 0.48f - 1.1f * (v - 0.4f)))), 255);
}

// all features of a layer as tiles, starting at x0, y0
static void drawTiles(smartMemory<uchar4> &picture, const Layer &layer, int x0, int y0, int scale, int columns, bool empty)
{
	const float high = empty ? INFINITY : (float)fmax(smartMeasure(layer).high, 1e-6);
	const int gap = 4, w = (int)layer.sizeX() * scale, h = (int)layer.sizeY() * scale, count = (int)layer.sizeZ(), rows = (count + columns - 1) / columns;
	smartFor2D(i, j, columns * (w + gap), rows * (h + gap), layer, picture)
	{
		const smartSize x = i % (w + gap), y = j % (h + gap), feature = i / (w + gap) + columns * (j / (h + gap));
		if (x < w && y < h && feature < layer.sizeZ()) picture(x0 + i, y0 + j) = heat(layer(x / scale, y / scale, feature) / high);
	};
}

struct Screen
{
	enum { LEFT = 24, TOP = 72, ZOOM = 2, RIGHT = 640 };
	smartMemory<uchar4> picture = smartOwn<uchar4>(WIDE, HIGH);

	void draw(smartWindow &window, const Layer &paper, const smartPipeline<float> &p, bool empty)
	{
		smartFor2D(i, j, WIDE, HIGH, picture, paper)
		{
			const smartSize x = (i - LEFT) / ZOOM, y = (j - TOP) / ZOOM;
			const bool onPaper = i >= LEFT && j >= TOP && x < PAPER && y < PAPER;
			const unsigned char v = onPaper ? (unsigned char)(28 + 227 * paper(x, y)) : 14;
			picture(i, j) = make_uchar4(v, v, v, 255);
		};
		const Layer small = p.layer("center"), lines = p.layer("lines"), shapes = p.layer("shapes"), chance = p.layer("chances");
		drawTiles(picture, small, RIGHT, TOP, 4, 1, empty);
		drawTiles(picture, lines, RIGHT + 136, TOP, 3, 4, empty);
		drawTiles(picture, shapes, RIGHT, 300, 4, 8, empty);
		smartFor2D(i, j, 10 * 50, 130, picture, chance)
		{
			const bool filled = !empty && 130 - j <= 2 + 128 * chance[i / 50];
			if (i % 50 < 38) picture(RIGHT + i, 478 + j) = filled ? make_uchar4(255, 176, 32, 255) : make_uchar4(28, 28, 28, 255);
		};

		window.clearLabels();
		window.label(LEFT, 48, "Draw a digit here");
		window.label(RIGHT, 48, "Centered");
		window.label(RIGHT + 136, 48, "8 kinds of lines");
		window.label(RIGHT, 276, "16 kinds of shapes");
		const std::vector<float> c = chance.toVector();
		const int best = (int)(std::max_element(c.begin(), c.end()) - c.begin());
		char text[100];
		if (empty) snprintf(text, sizeof(text), "Which digit?");
		else snprintf(text, sizeof(text), "Which digit? %d, %.0f %% sure", best, 100 * c[best]);
		window.label(RIGHT, 454, text);
		for (int d = 0; d < 10; d++) window.label((float)(RIGHT + 12 + 50 * d), 624, std::to_string(d).c_str());
		snprintf(text, sizeof(text), "C clears, 0 to 9 draw an example. The network takes %.2f ms", p.milliseconds() - p.milliseconds(1));
		window.label(LEFT, 652, text);
		window.show(picture);
	}
};

static int answerOf(const Layer &chance)
{
	const std::vector<float> c = chance.toVector();
	return (int)(std::max_element(c.begin(), c.end()) - c.begin());
}

// the digits that nobody trained with. the file has a header, then one byte for each pixel
static int checkFiles(const Weights &weights, const char *imagesPath, const char *labelsPath)
{
	auto read = [](const char *path, size_t header) {
		FILE *f = fopen(path, "rb");
		if (f == NULL) smartFail("cannot open %s", path);
		std::vector<unsigned char> data;
		unsigned char part[65536];
		for (size_t n; (n = fread(part, 1, sizeof(part), f)) > 0;) data.insert(data.end(), part, part + n);
		fclose(f);
		if (data.size() < header) smartFail("%s is not a file of MNIST", path);
		data.erase(data.begin(), data.begin() + header);
		return data;
	};
	const std::vector<unsigned char> images = read(imagesPath, 16), labels = read(labelsPath, 8);
	if (labels.empty() || images.size() != labels.size() * 28 * 28) smartFail("these files do not belong together");
	smartPipeline<float> p;
	addNetwork(p, weights);
	auto digit = smartOwn<float>(28, 28);
	std::vector<float> v(28 * 28);
	int right = 0;
	smartTimer timer;
	for (size_t n = 0; n < labels.size(); n++)
	{
		for (size_t i = 0; i < v.size(); i++) v[i] = images[n * v.size() + i] / 255.0f;
		digit = v;
		right += answerOf(p.run(digit)) == labels[n];
	}
	printf("%d of %d digits are right: %.2f %%. %.3f ms for each\n", right, (int)labels.size(), 100.0 * right / labels.size(), timer.milliseconds() / labels.size());
	return right > 0.98 * labels.size() ? 0 : 1;
}

int main(int argc, char **argv)
try
{
	const Weights weights;
	const bool check = argc > 1 && std::string(argv[1]) == "check";
	if (check && argc > 3) return checkFiles(weights, argv[2], argv[3]);

	smartPipeline<float> p;
	p.add("center", {28, 28}, [](const Layer &paper, Layer &small) { center(paper, small); });
	addNetwork(p, weights);
	auto paper = smartOwn<float>(PAPER, PAPER);

	if (check)
	{
		int right = 0;
		for (int digit = 0; digit < 10; digit++)
		{
			drawExample(paper, digit);
			const auto chance = p.run(paper);
			const int answer = answerOf(chance);
			printf("drawn: %d, answer: %d, %.1f %% sure\n", digit, answer, 100 * chance.get(answer));
			right += answer == digit;
		}
		clear(paper);
		if (smartMeasure(p.run(paper)).bad) printf("empty paper is a problem\n"), right = 0;
		printf("%d of 10 are right\n", right);
		return right == 10 ? 0 : 1;
	}

	Screen screen;
	if (argc > 1) // one picture
	{
		smartWindow window(WIDE, HIGH, "Smart CUDA digits", false);
		drawExample(paper, 3);
		for (int warm = 0; warm < 20; warm++) p.run(paper);
		screen.draw(window, paper, p, false);
		window.saveWindow(argv[1]);
		return 0;
	}

	smartWindow window(WIDE, HIGH, "Smart CUDA digits");
	bool held = false, empty = true;
	float lastX = 0, lastY = 0;
	while (window.isOpen())
	{
		if (window.pressed(GLFW_KEY_C) || window.pressed(GLFW_KEY_SPACE)) { clear(paper); empty = true; }
		for (int digit = 0; digit < 10; digit++) if (window.pressed(GLFW_KEY_0 + digit)) { drawExample(paper, digit); empty = false; }
		smartSize i = 0, j = 0;
		const bool now = window.mouse(i, j);
		const float x = (i - Screen::LEFT) / (float)Screen::ZOOM, y = (j - Screen::TOP) / (float)Screen::ZOOM;
		if (now && x > -20 && y > -20 && x < PAPER + 20 && y < PAPER + 20)
		{
			drawLine(paper, held ? lastX : x, held ? lastY : y, x, y);
			held = true; empty = false; lastX = x; lastY = y;
		}
		else held = false;
		p.run(paper);
		screen.draw(window, paper, p, empty);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
