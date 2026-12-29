// A map that you can turn and zoom. It reads between the elements of a small terrain, with a texture.
//
//     mapExample                       live. drag to move, scroll to zoom, Q and E turn, W changes what is outside of the map.
//                                      left of the line: the nearest element. right: blended. hold the right button to move the line
//     mapExample pictures              saves 2 pictures to a folder, without a window
//     mapExample benchmark             a texture against the same blending in normal code
#include "smartCuda_lib/smartCuda_window.h"

const int side = 256; // elements of the terrain in each direction

// ---- a terrain that fits together at its edges

smartAnywhere float randomAt(int i, int j, int period, int seed)
{
	unsigned int h = (unsigned int)((i % period + period) % period) * 374761393u + (unsigned int)((j % period + period) % period) * 668265263u + (unsigned int)seed * 2147483647u;
	h = (h ^ (h >> 13)) * 1274126177u;
	return ((h ^ (h >> 16)) & 0xFFFFFF) / 16777216.0f;
}
smartAnywhere float hills(float x, float y, int period, int seed)
{
	const int i = (int)floorf(x), j = (int)floorf(y);
	float u = x - i, v = y - j;
	u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v);
	return (1 - v) * ((1 - u) * randomAt(i, j, period, seed) + u * randomAt(i + 1, j, period, seed)) + v * ((1 - u) * randomAt(i, j + 1, period, seed) + u * randomAt(i + 1, j + 1, period, seed));
}
smartCompute makeTerrain(smartView<float, smartWrite> height)
{
	if (smartX() >= height.sizeX() || smartY() >= height.sizeY()) return;
	float sum = 0, size = 0.5f;
	for (int k = 0, period = 4; k < 6; k++, period *= 2, size *= 0.5f)
		sum += size * hills((float)smartX() * period / side, (float)smartY() * period / side, period, k);
	height(smartX(), smartY()) = sum; // 0 to 1
}

// ---- the map

struct Look { float x, y, zoom, cosine, sine; int line; }; // the middle in elements, pixels for each element, and the turn

smartAnywhere float3 colorOfHeight(float h)
{
	if (h < 0.42f) return make_float3(0.10f + h * 0.3f, 0.25f + h * 0.6f, 0.45f + h * 0.8f); // water
	if (h < 0.45f) return make_float3(0.85f, 0.78f, 0.55f);
	if (h < 0.58f) return make_float3(0.30f + (h - 0.45f), 0.58f - (h - 0.45f), 0.25f);
	if (h < 0.68f) return make_float3(0.48f, 0.42f, 0.34f);
	return make_float3(0.95f, 0.96f, 0.98f);
}
smartAnywhere unsigned char toByte(float v) { return (unsigned char)(v < 0 ? 0 : v > 1 ? 255 : 255 * v); }

smartCompute drawMap(smartTextureView<float> smooth, smartTextureView<float> nearest, smartView<uchar4, smartWrite> picture, Look look)
{
	const smartSize i = smartX(), j = smartY();
	if (i >= picture.sizeX() || j >= picture.sizeY()) return;
	if (i == look.line) { picture(i, j) = make_uchar4(255, 160, 0, 255); return; }
	const float px = (i - picture.sizeX() * 0.5f) / look.zoom, py = (j - picture.sizeY() * 0.5f) / look.zoom;
	const float x = look.x + px * look.cosine - py * look.sine, y = look.y + px * look.sine + py * look.cosine;

	const bool blended = i > look.line;
	const float h = blended ? smooth(x, y) : nearest(x, y);
	// the slope, for the light from the top left
	const float east = blended ? smooth(x + 1, y) - smooth(x - 1, y) : nearest(x + 1, y) - nearest(x - 1, y);
	const float south = blended ? smooth(x, y + 1) - smooth(x, y - 1) : nearest(x, y + 1) - nearest(x, y - 1);
	const float light = h < 0.42f ? 1 : 1 + 5 * (east + south);
	const float3 c = colorOfHeight(h);
	picture(i, j) = make_uchar4(toByte(c.x * light), toByte(c.y * light), toByte(c.z * light), 255);
}

// ---- how fast is it? a picture or a volume, turned and read at every element

smartAnywhere smartSize inside(smartSize i, smartSize n) { return i < 0 ? 0 : i >= n ? n - 1 : i; }
smartAnywhere float mixed(float a, float b, float t) { return a + (b - a) * t; }

smartCompute turnTexture(smartTextureView<float> in, smartView<float, smartWrite> out, float c, float s)
{
	const smartSize i = smartX(), j = smartY();
	if (i >= out.sizeX() || j >= out.sizeY()) return;
	const float px = i - out.sizeX() * 0.5f, py = j - out.sizeY() * 0.5f;
	out(i, j) = in(out.sizeX() * 0.5f + px * c - py * s, out.sizeY() * 0.5f + px * s + py * c);
}
smartCompute turnByHand(smartView<float> in, smartView<float, smartWrite> out, float c, float s)
{
	const smartSize i = smartX(), j = smartY();
	if (i >= out.sizeX() || j >= out.sizeY()) return;
	const float px = i - out.sizeX() * 0.5f, py = j - out.sizeY() * 0.5f;
	const float x = out.sizeX() * 0.5f + px * c - py * s, y = out.sizeY() * 0.5f + px * s + py * c, u = floorf(x), v = floorf(y);
	const smartSize x0 = inside((smartSize)u, in.sizeX()), x1 = inside((smartSize)u + 1, in.sizeX()), y0 = inside((smartSize)v, in.sizeY()), y1 = inside((smartSize)v + 1, in.sizeY());
	out(i, j) = mixed(mixed(in(x0, y0), in(x1, y0), x - u), mixed(in(x0, y1), in(x1, y1), x - u), y - v);
}
// along the diagonals of a volume, as in ray casting
smartCompute throughTexture(smartTextureView<float> in, smartView<float, smartWrite> out, int steps)
{
	const smartSize i = smartX(), j = smartY();
	if (i >= out.sizeX() || j >= out.sizeY()) return;
	float sum = 0;
	for (int k = 0; k < steps; k++) sum += in(i * 0.5f + k * 0.31f, j * 0.5f + k * 0.27f, k * 0.93f);
	out(i, j) = sum / steps;
}
smartCompute throughByHand(smartView<float> in, smartView<float, smartWrite> out, int steps)
{
	const smartSize i = smartX(), j = smartY();
	if (i >= out.sizeX() || j >= out.sizeY()) return;
	float sum = 0;
	for (int k = 0; k < steps; k++)
	{
		const float x = i * 0.5f + k * 0.31f, y = j * 0.5f + k * 0.27f, z = k * 0.93f, u = floorf(x), v = floorf(y), w = floorf(z);
		const smartSize x0 = inside((smartSize)u, in.sizeX()), x1 = inside((smartSize)u + 1, in.sizeX()), y0 = inside((smartSize)v, in.sizeY()), y1 = inside((smartSize)v + 1, in.sizeY());
		const smartSize z0 = inside((smartSize)w, in.sizeZ()), z1 = inside((smartSize)w + 1, in.sizeZ());
		sum += mixed(mixed(mixed(in(x0, y0, z0), in(x1, y0, z0), x - u), mixed(in(x0, y1, z0), in(x1, y1, z0), x - u), y - v),
			mixed(mixed(in(x0, y0, z1), in(x1, y0, z1), x - u), mixed(in(x0, y1, z1), in(x1, y1, z1), x - u), y - v), z - w);
	}
	out(i, j) = sum / steps;
}
static int benchmark()
{
#ifdef SMART_CUDA
	const int w = 2048, deep = 256;
#else
	const int w = 512, deep = 64;
#endif
	auto in = smartOwn<float>(w, w), out = smartOwn<float>(w, w), out2 = smartOwn<float>(w, w);
	smartFor2D(i, j, w, w, in) { in(i, j) = hills(i * 0.05f, j * 0.05f, 1000, 1); };
	smartTexture<float> texture(in);
	const float c = cosf(0.5f), s = sinf(0.5f);
	smartBenchmark flat("Turn a picture", 21);
	flat.add("normal code", [&] { smartLaunch(turnByHand, out.shape(), in, out, c, s); });
	flat.add("smartTexture", [&] { smartLaunch(turnTexture, out.shape(), texture, out2, c, s); });
	flat.add("smartTexture, new data each time", [&] { texture = in; smartLaunch(turnTexture, out.shape(), texture, out2, c, s); });
	flat.run();
	flat.check(out, out2, 0.01);
	flat.print();

	auto volume = smartOwn<float>(deep, deep, deep), sum = smartOwn<float>(2 * deep, 2 * deep), sum2 = smartOwn<float>(2 * deep, 2 * deep);
	smartFor3D(i, j, k, deep, deep, deep, volume) { volume(i, j, k) = hills(i * 0.1f + k * 0.03f, j * 0.1f - k * 0.05f, 1000, 2); };
	smartTexture<float> solid(volume);
	smartBenchmark rays("Rays through a volume", 21);
	rays.add("normal code", [&] { smartLaunch(throughByHand, sum.shape(), volume, sum, deep); });
	rays.add("smartTexture", [&] { smartLaunch(throughTexture, sum2.shape(), solid, sum2, deep); });
	rays.run();
	rays.check(sum, sum2, 0.01);
	rays.print();
	return flat.passed() && rays.passed() ? 0 : 1;
}

int main(int argc, char **argv)
try
{
	if (argc > 1 && strcmp(argv[1], "benchmark") == 0) return benchmark();
	const int w = 1100, h = 700;
	auto height = smartOwn<float>(side, side);
	auto picture = smartOwn<uchar4>(w, h);
	smartLaunch(makeTerrain, height.shape(), height);

	const smartEdge edges[] = {smartEdgeWrap, smartEdgeMirror, smartEdgeSame, smartEdgeZero};
	const char *names[] = {"the map again", "the map as in a mirror", "the last element", "nothing"};
	int edge = 0;
	smartTexture<float> smooth(height, edges[edge]), nearest(height, edges[edge], smartNearest);
	float x = side / 2, y = side / 2, zoom = 5, angle = 0.3f, line = 0.5f;
	auto draw = [&] { smartLaunch(drawMap, picture.shape(), smooth, nearest, picture, Look{x, y, zoom, cosf(angle), sinf(angle), (int)(line * w)}); };

	if (argc > 1)
	{
		char path[1024];
		for (float z : {3.0f, 14.0f})
		{
			zoom = z;
			draw();
			snprintf(path, sizeof(path), "%s/map_%d.png", argv[1], (int)z);
			smartSave(picture, path);
		}
		return 0;
	}

	smartWindow window(w, h, "Smart CUDA map");
	bool dragging = false;
	smartSize lastI = 0, lastJ = 0;
	while (window.isOpen())
	{
		smartSize i, j;
		if (window.mouse(i, j))
		{
			if (dragging)
			{
				const float dx = (lastI - i) / zoom, dy = (lastJ - j) / zoom;
				x += dx * cosf(angle) - dy * sinf(angle);
				y += dx * sinf(angle) + dy * cosf(angle);
			}
			dragging = true; lastI = i; lastJ = j;
		}
		else dragging = false;
		if (window.mouse(i, j, GLFW_MOUSE_BUTTON_RIGHT)) line = (float)i / w;
		if (window.held('Q')) angle += 0.02f;
		if (window.held('E')) angle -= 0.02f;
		zoom *= powf(1.1f, (float)window.scroll());
		zoom = zoom < 0.5f ? 0.5f : zoom > 60 ? 60 : zoom;
		if (window.pressed('W'))
		{
			edge = (edge + 1) % 4;
			smooth = smartTexture<float>(height, edges[edge]);
			nearest = smartTexture<float>(height, edges[edge], smartNearest);
		}
		draw();
		char text[200];
		snprintf(text, sizeof(text), "%.1f pixels for each element. left: nearest, right: blended\noutside: %s", zoom, names[edge]);
		window.label(text);
		window.show(picture);
	}
}
catch (const std::exception &e)
{
	printf("%s\n", e.what());
	return 1;
}
