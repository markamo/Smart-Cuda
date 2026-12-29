// One rain map from three sources that are all wrong in another way: data fusion with the operators of a pipeline.
//
//     fusionExample                  opens the window. arrows: the layer, and the knob. V: fuse, average or the first one. A: all layers
//     fusionExample check            compares the result with the true rain, which is known because it is made up
//     fusionExample snapshots        saves all layers to this folder
//
// radar     every 250 m, but noisy, and it sees nothing behind the mountain
// gauges    60 places, nearly exact there, and less certain further away
// forecast  complete, but only every 4 km, and not very accurate
#include "smartCuda_lib/smartCuda_window.h"

enum { WIDTH = 640, HEIGHT = 480, COARSE = 16, GAUGES = 60 };
struct Gauge { float x, y, rain; };

// the true rain in mm/h, for x and y from 0 to 1. storms move with the time
smartAnywhere float trueRain(float x, float y, float time)
{
	float rain = 1;
	for (int s = 0; s < 6; s++)
	{
		const float cx = 0.5f + 0.4f * sinf(s * 2.1f + time * 0.3f), cy = 0.5f + 0.4f * cosf(s * 3.7f + time * 0.2f), size = 0.08f + 0.02f * (s % 4);
		rain += (4 + 2 * s) * expf(-((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (2 * size * size));
	}
	return rain;
}

// random numbers with an average of 0 and a standard deviation of 1, always the same for the same position
smartAnywhere float noise(unsigned int i, unsigned int j, unsigned int which)
{
	float u[2];
	for (unsigned int k = 0; k < 2; k++)
	{
		unsigned int n = i * 73856093u ^ j * 19349663u ^ (which * 2 + k + 1) * 83492791u;
		n = (n ^ (n >> 16)) * 0x7feb352du;
		n = (n ^ (n >> 15)) * 0x846ca68bu;
		u[k] = ((n ^ (n >> 16)) >> 8) / 16777216.0f;
	}
	return sqrtf(-2 * logf(1 - u[0])) * cosf(6.2831853f * u[1]);
}

// measures the rain with an error. NaN: hidden behind the mountain
smartCompute measure(smartView<float, smartWrite> out, float error, float time, bool mountain, int which)
{
	const smartSize i = smartX(), j = smartY();
	if (i >= out.sizeX() || j >= out.sizeY()) return;
	const float x = (i + 0.5f) / out.sizeX(), y = (j + 0.5f) / out.sizeY();
	out(i, j) = trueRain(x, y, time) + error * noise((unsigned int)i, (unsigned int)j, which);
	if (mountain && x > 0.55f && fabsf(y - 0.5f) < 0.45f * (x - 0.55f)) out(i, j) = NAN;
}

// from the gauges to a map. close gauges count more
smartCompute spread(smartView<Gauge> gauges, smartView<float, smartWrite> map)
{
	const smartSize i = smartX(), j = smartY();
	if (i >= map.sizeX() || j >= map.sizeY()) return;
	const float x = (i + 0.5f) / map.sizeX(), y = (j + 0.5f) / map.sizeY();
	float sum = 0, weights = 0;
	for (smartSize g = 0; g < gauges.size(); g++)
	{
		const float d = (gauges[g].x - x) * (gauges[g].x - x) + (gauges[g].y - y) * (gauges[g].y - y) + 1e-5f;
		sum += gauges[g].rain / (d * d);
		weights += 1 / (d * d);
	}
	map(i, j) = sum / weights;
}
// how far is the next gauge? 1: the width of the map
smartCompute distance(smartView<Gauge> gauges, smartView<float, smartWrite> map)
{
	const smartSize i = smartX(), j = smartY();
	if (i >= map.sizeX() || j >= map.sizeY()) return;
	const float x = (i + 0.5f) / map.sizeX(), y = (j + 0.5f) / map.sizeY();
	float nearest = 10;
	for (smartSize g = 0; g < gauges.size(); g++) nearest = fminf(nearest, sqrtf((gauges[g].x - x) * (gauges[g].x - x) + (gauges[g].y - y) * (gauges[g].y - y)));
	map(i, j) = nearest;
}
// an own function for the pipeline: the error of a gauge, and what is added on the way
smartAnywhere float errorAway(float distance, float atGauge, float added) { return sqrtf(atGauge * atGauge + distance * added * distance * added); }

double squareError(const std::vector<float> &a, const std::vector<float> &b, bool onlyWhereKnown = false)
{
	double sum = 0, count = 0;
	for (size_t i = 0; i < a.size(); i++) if (!onlyWhereKnown || a[i] == a[i]) { sum += (double)(a[i] - b[i]) * (a[i] - b[i]); count++; }
	return sqrt(sum / count);
}

int main(int argc, char **argv)
try
{
	const float radarError = 1.5f, forecastError = 1.5f, gaugeError = 0.2f;
	auto radar = smartOwn<float>(WIDTH, HEIGHT), forecast = smartOwn<float>(WIDTH / COARSE, HEIGHT / COARSE);
	auto stations = smartOwn<Gauge, smartHost>(GAUGES);
	auto gauges = smartOwn<Gauge>(GAUGES);
	auto observe = [&](float time)
	{
		smartLaunch(measure, radar.shape(), radar, radarError, time, true, 1);
		smartLaunch(measure, forecast.shape(), forecast, forecastError, time, false, 2);
		for (int g = 0; g < GAUGES; g++)
		{
			Gauge &s = stations(g);
			s.x = 0.5f + 0.48f * sinf(g * 12.9898f); // spread over the map
			s.y = 0.5f + 0.48f * sinf(g * 78.233f + 1);
			s.rain = trueRain(s.x, s.y, time) + gaugeError * noise(g, 0, 3);
		}
		gauges = stations;
	};
	observe(0);

	smartPipeline<float> p; // the first input is the radar
	auto coarse = p.input<float>("coarse forecast");
	auto stationsIn = p.input<Gauge>("stations");
	auto radarIs = p.knob("radar error", radarError, 0.1, 10);
	auto forecastIs = p.knob("forecast error", forecastError * 2 / 3, 0.1, 10); // p.resize() goes smoothly between the values, which averages their noise
	auto added = p.knob("gauge error away", 20.0f, 0, 100);                     // with real data: leave out one gauge after the other, and compare

	auto model = p.resize("forecast", coarse, p.input());                              // the size of the radar
	auto places = p.add("gauges", {WIDTH, HEIGHT}, spread, stationsIn);
	auto away = p.add("distance", {WIDTH, HEIGHT}, distance, stationsIn);
	auto placesError = p.add("gauge error", smartCall<errorAway>, away, gaugeError, added);
	auto radarErrors = p.add("radar error", smartOps::scale, p.input(), 0.0f, radarIs); // the same everywhere. NaN stays NaN
	auto modelErrors = p.add("forecast error", smartOps::scale, model, 0.0f, forecastIs);
	auto left = p.add("error left", smartOps::fuseError, p.input(), radarErrors, places, placesError, model, modelErrors);
	p.add("rain", smartOps::fuse, p.input(), radarErrors, places, placesError, model, modelErrors);
	p.addVersion("rain", "average", smartOps::average, p.input(), places, model);
	p.addVersion("rain", "first", smartOps::first, p.input(), places, model);     // radar, and gauges only where it is missing
	p.setInput(coarse, forecast);
	p.setInput(stationsIn, gauges);

	const std::string mode = argc > 1 ? argv[1] : "";
	if (mode == "check")
	{
		std::vector<float> truth(WIDTH * HEIGHT);
		double fused = 0, average = 0, first = 0, expected = 0, alone[3] = {0, 0, 0};
		const int times = 5;
		for (int t = 0; t < times; t++)
		{
			observe((float)t);
			for (int j = 0; j < HEIGHT; j++) for (int i = 0; i < WIDTH; i++) truth[i + WIDTH * j] = trueRain((i + 0.5f) / WIDTH, (j + 0.5f) / HEIGHT, (float)t);
			p.chooseVersion("rain", "rain");
			fused += squareError(p.run(radar).toVector(), truth) / times;
			expected += squareError(p.layer(left).toVector(), std::vector<float>(truth.size(), 0)) / times;
			alone[0] += squareError(radar.toVector(), truth, true) / times;
			alone[1] += squareError(p.layer(places).toVector(), truth) / times;
			alone[2] += squareError(p.layer(model).toVector(), truth) / times;
			p.chooseVersion("rain", "average");
			average += squareError(p.run().toVector(), truth) / times;
			p.chooseVersion("rain", "first");
			first += squareError(p.run().toVector(), truth) / times;
		}
		printf("typical error in mm/h, from %d maps\n", times);
		printf("  radar      %.2f, only where it sees something\n  gauges     %.2f\n  forecast   %.2f\n", alone[0], alone[1], alone[2]);
		printf("  first      %.2f\n  average    %.2f\n  fused      %.2f, and it expects %.2f\n", first, average, fused, expected);
		const bool good = fused < alone[0] && fused < alone[1] && fused < alone[2] && fused < average && fused < first && fused < 1.5 * expected && expected < 1.5 * fused;
		printf(good ? "good\n" : "WRONG: fused should be the best, and close to what it expects\n");
		return good ? 0 : 1;
	}
	if (mode != "")
	{
		p.run(radar);
		p.save(argv[1]);
		smartSave(p.overview(1600, 900), (mode + "/overview.png").c_str());
		smartSave(p, (mode + "/process.png").c_str()); // boxes and arrows
		return 0;
	}
	smartWindow window(960, 720, "Smart CUDA: one rain map from three sources");
	for (float time = 0; window.isOpen(); time += 0.01f)
	{
		observe(time);
		p.run(radar);
		window.show(p);
	}
	return 0;
}
catch (const std::exception &e)
{
	fprintf(stderr, "%s\n", e.what());
	return 1;
}
