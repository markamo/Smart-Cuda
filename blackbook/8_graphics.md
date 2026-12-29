# 8. Graphics

How to see what your program does: charts, maps, 3D views and whole pipelines, live in a window or as pictures. You bring the data, and the library draws the rest. Short solutions are also in the [recipes](2_recipes.md#seeing), and every name is in the [reference](3_reference.md#smartpage-pagecolumns-rows).

## Which one do I need?

| You want | Use |
|---|---|
| a quick look at one array | `smartSave(a, "a.png");` |
| the same, live | `window.show(a);` |
| charts, maps and 3D views, with axes and names, one or several | `smartPage` |
| all steps of a calculation, and what is between them | `smartSave(pipeline, "process.png");` or a page with `pipeline(p)` |
| to save the data itself, and look at it later | `smartRecorder` and `smartRecording` |
| a picture that nobody has thought of yet | your own kernel that fills `smartMemory<uchar4>`, and `page[0].picture(p)` around it |
| a figure for a paper | matplotlib. `a.toVector()` and a file bring the data there |

Everything is drawn by normal kernels, straight from GPU memory. So pictures need no window and no screen, and it also works in the CPU version, only slower.

## A live program from start to end
![A plate with two flames, and the heat along its middle](../docs/page_heat.png)

First make the page, once. Then compute and call `update` in the loop:
<!-- code: window -->
```C++
smartCompute spread(smartView<float> now, smartView<float, smartWrite> next)
{
	smartSize i = smartX(), j = smartY();
	if (i < 1 || j < 1 || i >= now.sizeX() - 1 || j >= now.sizeY() - 1) return;
	next(i, j) = now(i, j) + 0.24f * (now(i - 1, j) + now(i + 1, j) + now(i, j - 1) + now(i, j + 1) - 4 * now(i, j));
}

int main()
{
	const int n = 256;
	auto now = smartOwn<float>(n, n), next = smartOwn<float>(n, n);
	smartFor2D(i, j, n, n, now, next) { now(i, j) = next(i, j) = i < 20 ? 1 : 0; }; // a hot edge

	smartWindow window(1300, 720, "Heat");
	smartPage page(2, 1);                                                      // 2 columns, 1 row
	page[0].title("The plate").image(now, "heat", smartHeat, 0, 1);
	page[1].title("Along the middle").line(now.slice(n / 2, 1), "middle").rangeY(0, 1);

	while (window.isOpen())
	{
		for (int step = 0; step < 20; step++)
		{
			smartLaunch(spread, now.shape(), now, next);
			page.update(now, next);                                            // swaps them, and the page follows
		}
		window.show(page);
	}
	smartSave(page, "heat.png", 1300, 720);                                    // the same page as a picture
}
```
The whole program is [examples/heat.cu](../examples/heat.cu), with flames that you hold yourself.

## New data
`page.update` says which data to show, and draws nothing. `window.show(page)` draws, and reads the mouse and the keys.

| | When |
|---|---|
| `window.show(page)` | once for each frame, at the end of the loop. Also if nothing has changed or your program is paused, or the window freezes |
| `smartSave(page, "a.png")` | for a picture. It needs no window |
| `page.update(...)` | only if the data is somewhere else than before, see below |

A page borrows `smartMemory`: it draws what is in the array at that moment. A `std::vector` is copied. So:

| What happens in your loop | What the page needs |
|---|---|
| A kernel writes into an array that the page shows | nothing |
| Two arrays take turns: `now` and `next` | `page.update(now, next);` instead of `swap(now, next);`, after every step |
| A `std::vector` has changed | `page.update("name", data);`, once for each frame |
| The result is in another array | `page.update("name", other);` |

* `page.update(now, next)` exchanges the two like `swap`. What showed `now` shows the new `now`, also if it only showed a slice of it. It costs almost nothing, so call it for every step.
* `page.update("name", ...)` takes the same arrays as the call that made the layer, in the same order and of the same types. The colors, the range and the place of the camera stay.

<!-- code
std::vector<float> steps, errors;
auto points = smartOwn<float3>(100);
auto speed = smartOwn<float>(100);
---
CHECK(page[0].isShown("error") && page[1].isShown("cloud"));
-->
```C++
smartPage page(2, 1);
page[0].title("Is it getting better?").axes("step", "error").line(steps, errors, "error"); // still empty
page[1].points(points, speed, 0.02f, "cloud");

for (int k = 0; k < 100; k++)
{
	steps.push_back(k);
	errors.push_back(1.0f / (k + 1));
	page.update("error", steps, errors);     // a vector is copied: give it again when it has changed
}
page.update("cloud", points, speed);         // two arrays, like in points() above
smartSave(page, "error.png", 1000, 500);
```
Two panels can have layers with the same name. Then say which one you mean: `page[0].update("error", steps, errors);`. With the normal `swap(now, next)`, a page keeps showing the memory that it was given, which is now `next`.

### How many steps for each frame?
The window only shows what is there when you call `window.show(page)`. With 20 steps in the inner loop you see every 20th step. The ones between are computed, but never drawn, and they do not wait in a queue. That is what you want for most simulations: one step changes too little to see, and drawing each one would slow the program down.

| You want | Do |
|---|---|
| to see every step | one step for each `window.show(page)` |
| a faster film | more steps for each frame |
| a window that reacts well, on every GPU | as many steps as fit into about 10 ms |

While the steps are running, the window does not react to the mouse. If one frame takes longer than about 50 ms, it feels slow: do fewer steps. The last row, as code:
<!-- code: window
smartCompute grow(smartView<float> now, smartView<float, smartWrite> next) { if (smartX() < now.size()) next[smartX()] = now[smartX()] + 1; }
auto now = smartOwn<float>(64, 64), next = smartOwn<float>(64, 64);
smartWindow window(400, 400, "Steps");
smartPage page;
page[0].image(now, "heat");
---
CHECK(now.get(0) >= 60 && next.get(0) == now.get(0) - 1);
-->
```C++
while (window.isOpen())
{
	smartTimer timer;
	do
	{
		for (int step = 0; step < 20; step++)
		{
			smartLaunch(grow, now.size(), now, next);
			page.update(now, next);
		}
	}
	while (timer.milliseconds() < 10); // waits for the kernels, so do not ask after every step
	window.show(page);
}
```

### Films, slow and fast motion
`smartFilm` records a page as `.mp4`. Each `film.add(page)` is one picture, and the film shows 30 of them in a second. How long your program computes for a picture does not matter: also a simulation that needs a minute for each step becomes an even film.
<!-- code
smartCompute flow(smartView<float> now, smartView<float, smartWrite> next) { smartSize i = smartX(), j = smartY(); if (i < now.sizeX() && j < now.sizeY()) next(i, j) = now((i + 1) % now.sizeX(), j); }
auto now = smartOwn<float>(64, 48), next = smartOwn<float>(64, 48);
smartFor2D(i, j, 64, 48, now) { now(i, j) = i < 32; };
smartPage page;
page[0].image(now, "heat", smartHeat, 0, 1);
---
CHECK(film.size() == 60 && film.seconds() == 2);
-->
```C++
const int stepsForEachPicture = 2;          // 1 is slow motion with every detail, 100 is fast motion
smartFilm film("heat.mp4", 1280, 720);      // size, then the pictures for each second: 30
for (int picture = 0; picture < 60; picture++)
{
	for (int step = 0; step < stepsForEachPicture; step++)
	{
		smartLaunch(flow, now.shape(), now, next);
		page.update(now, next);
	}
	film.add(page);                         // instead of window.show(page), or together with it
}
film.finish();                              // 60 pictures: 2 seconds
```
| You want | Do |
|---|---|
| fast motion | more steps for each picture |
| slow motion, with every step | one step for each picture |
| even slower | smaller time steps in the simulation, or fewer pictures for each second: `smartFilm film("a.mp4", 1280, 720, 10)` |
| to record what you do in a window | `film.add(page);` before `window.show(page);`. Zooming and turning are in the film, and it runs faster or slower than you saw it if the window does not show 30 pictures in a second |
| a film of your own pictures | `film.add(p)` with `smartMemory<uchar4>` in the size of the film |

It needs the program [ffmpeg](https://ffmpeg.org) (`sudo apt install ffmpeg`), and also writes `.mov`, `.mkv`, `.webm` and `.gif`. `heatExample 300 heat.mp4` records the heat example.

### Save the data, not only the picture
A film shows what you chose to see. With the data you can choose again: other colors, another view, another question, without computing for hours.
<!-- code
auto now = smartOwn<float>(64, 48);
---
CHECK(record.size() == 5 && times.size() == 5);
CHECK(smartRecording<double>("times.npy").step(4).get(0) == 2);
-->
```C++
smartRecorder record("water.npy"), times("times.npy");
for (int step = 0; step < 5; step++)
{
	record.add(now);        // a snapshot: the next kernel can change the array right away
	times.add(step * 0.5);  // one number for each step
}
record.finish();
times.finish();
```
`add` copies the array to other memory of the GPU, which is quick. From there it goes to the CPU while your kernels already run, and a thread writes it to the disk. Saving 100 times 4 MB, during 10 000 steps with 1024 x 1024 cells on a TITAN RTX:

| | Time of the simulation | |
|---|---|---|
| without saving | 263 ms | |
| `a.toVector()` and `fwrite` | 561 to 675 ms | 2 times slower |
| `smartRecorder` | about 273 ms | 4 % slower |

Measure it on your computer with `recordExample benchmark folder`. The operating system can still be busy with the disk for a while after that.

**Can the disk keep up?** The size of an array times how often you save it each second. A fast SSD writes 2 to 3 GB in a second, an older one 0.5. 1024 x 1024 floats are 4 MB. If it is too much, save every 100th step, or only a part: `record.add(now.slice(100, 50))`.

| If the queue is full | |
|---|---|
| `smartRecorder record("a.npy");` | `add` waits. Nothing is lost, and the simulation slows down |
| `smartRecorder record("a.npy", smartSkipIfFull);` | `add` returns `false`, and this step is not saved. Then save the time of each step that is: `if (record.add(now)) times.add(t);` |

The third argument is how many arrays can be on their way, 4 if you do not say. Each needs its size on the GPU and on the CPU, and more only help if the disk is sometimes slow.

To play it back, `smartRecording<float> saved("water.npy")` reads any step, in any order, always into the same memory. So a page only needs it once: `page[0].image(saved.step(0))`, and then `saved.step(k)`. [examples/record.cu](../examples/record.cu) plays forwards, backwards and step by step.

The files are those of numpy, and files from `np.save` can be read too: `np.load("water.npy", mmap_mode="r")` does not load all of it. If your program is stopped, all but about the last second can still be read.

## Charts
![Charts next to each other](../docs/page_charts.png)

`scatter`, `line`, `area`, `band`, `bars`, `histogram` and `level`. They can be mixed in one panel, and each gets the next color and its name at the top.
<!-- code
std::vector<float> day, measured, model, low, high;
for (int d = 0; d < 100; d++) { day.push_back(d); model.push_back(20 + 10 * sinf(d * 0.1f)); measured.push_back(model[d] + d % 3 - 1); low.push_back(model[d] - 3); high.push_back(model[d] + 3); }
---
CHECK(page[0].isShown("limit"));
-->
```C++
smartPage page(3, 1);
page[0].span(2).title("River").axes("day", "flow (m3/s)")   // two columns wide. so the next panel is page[2]
	.band(day, low, high, "uncertain").line(day, model, "model").scatter(day, measured, "measured").level(28, "limit");
page[2].title("How often?").histogram(measured, 20);
smartSave(page, "river.png", 1400, 500);
```
* A number that is missing is `NaN`. A line has a gap there.
* `logX()` and `logY()` for values over many powers of ten, `equal()` when both directions are the same thing.
* More than 20 000 points become a map of how many there are. A million points are no problem.
* One question for each panel. Two quantities with different units belong in two panels, not on two axes.

### Shaded areas
![Points in a quarter circle that is shaded, and three shades of blue for how far off an estimate of pi usually is](../docs/page_pi.png)

`area` shades between a line and 0, and `band` between two lines. `opacity`, from 0 to 1, says how strong. Several shades of one color show how likely something is:
<!-- code
std::vector<float> x, y, zero, one, two;
for (int k = 0; k <= 60; k++) { x.push_back(k * 0.1f - 3); y.push_back(expf(-x[k] * x[k] / 2)); zero.push_back(0); one.push_back(1 + k * 0.05f); two.push_back(2 + k * 0.1f); }
auto curveX = smartOwn<float>(61), curve = smartOwn<float>(61);
curveX = x; curve = y;
---
CHECK(page[0].isShown("the middle") && page[1].isShown("68 of 100"));
-->
```C++
smartPage page(2, 1);
page[0].title("Area under a curve").area(curveX, curve, "all").opacity(0.15f)
	.area(curveX.slice(20, 21), curve.slice(20, 21), "the middle").sameColor().opacity(0.5f); // only from -1 to 1

page[1].title("How far off?")
	.band(x, zero, two, "95 of 100").opacity(0.2f)
	.band(x, zero, one, "68 of 100").sameColor().opacity(0.4f);   // on top of the first, so it looks stronger
smartSave(page, "shades.png", 1200, 500);
```
`opacity`, `sameColor` and `color(make_uchar4(250, 200, 40, 255))` belong to the chart right before them, and work for every kind of chart. An area keeps its line at full strength. The [pi example](../examples/pi.cu) made the picture.

## Maps
`image` shows 2D data as colors, with row 0 at the top. `contours` adds lines between levels. Your own units are the last four numbers of `axes`:
<!-- code
auto height = smartOwn<float>(200, 120);
smartFor2D(i, j, 200, 120, height) { height(i, j) = sinf(i * 0.1f) * cosf(j * 0.1f); };
---
CHECK(page.size() == 1);
-->
```C++
smartPage page;
page[0].title("A pond").axes("east (m)", "south (m)", 0, 20, 0, 12)  // 200 x 120 elements are 20 x 12 meters
	.contours(height, 8, "height", smartHeat, -1, 1)
	.note(50, 40, "a stone");                                         // at an element, not in meters
smartSave(page, "pond.png", 900, 600);
```
Without a range, the colors go from the lowest to the highest value of each picture. In a film or a live program, give the range, or the colors change their meaning all the time.

For 3D data: `slice(volume, smartAlongZ)`. Or all at once with `page.explore(volume)`:

![Three slices of a made-up head, and a 3D view with one corner cut out](../docs/page_scan.png)

## 3D
| Data | Call |
|---|---|
| a value at each place of a 3D grid | `volume(a, smartGlow)`, `smartSurface` or `smartVoxels`, or `surface(a, level)` |
| points or balls | `points(p, radius)`, `balls(p, values, radius)` |
| triangles | `mesh(points, triangles)` |
| heights | `terrain(heights)`, then `.water()`, `.groundwater()`, `.below()`, `.paint()` |
| a flow | `streamlines(u, v, w)`, `arrows(u, v, w)`. In 2D with `u` and `v` |

![Land with a lake, a block cut open to show groundwater and layers, a map and a chart](../docs/page_land.png)

Points, balls and meshes are in a scene from -1 to 1. If yours is larger, set `page[0].camera.radius`. `balls`, `mesh`, `surface`, `streamlines` and `arrows` can be together in one scene. The [recipes](2_recipes.md#show-a-flow-a-mesh-or-the-surface-of-a-volume) have an example of each.

## A pipeline as a picture
![A pipeline with three inputs that makes one rain map, as boxes and arrows](../docs/process.png)

One line shows the whole process: what each stage reads, what comes out, its shape and its time.
<!-- code
auto image = smartOwn<float>(64, 48);
smartFor2D(i, j, 64, 48, image) { image(i, j) = (float)(i * j); };
---
CHECK(boxes.sizeX() == 800 && page.size() == 2);
-->
```C++
smartPipeline<float> p;
auto factor = p.knob("factor", 2.0f, 0, 5);
auto bright = p.add("bright", smartOps::scale, p.input(), factor, 0.0f);
auto change = p.add("change", smartOps::difference, bright, p.input());
p.add("both", smartOps::average, bright, change);

smartSave(p, "plan.png");                       // before the first run: only names and arrows
p.run(image);
smartSave(p, "process.png");                    // now with the layers. the size fits by itself

auto boxes = smartDrawPipeline(p, 800, 600);    // or as smartMemory<uchar4>, in a size of your own
smartPage page(2, 1);
page[0].title("The process").pipeline(p);       // live, next to other panels
page[1].title("The result").image(p.layer("both"));
```
* A click on a box in a window shows this layer alone, and another click goes back.
* The numbers of the knobs and the time of everything are at the bottom. A stage that is switched off is gray.
* Inputs have a blue edge. Long pipelines continue in the next row.
* 3D layers are shown with all their planes, 1D layers as a line, and single numbers as text. Other types only have a name.
* For a drawing that you want to change by hand, `p.graph()` gives the same plan as text for Graphviz.

[examples/pipeline.cu](../examples/pipeline.cu) shows it live with the key W, and [examples/fusion.cu](../examples/fusion.cu) made the picture above.

## The mouse and the keys
Dragging moves, scrolling zooms, and H shows all keys. You can [choose your own](2_recipes.md#use-other-keys). To let the user draw into the data, ask the panel where the mouse is:
<!-- code: window -->
```C++
int main()
{
	auto plate = smartOwn<float>(200, 100);
	smartWindow window(900, 500, "Draw");
	smartPage page;
	page[0].image(plate, "heat", smartHeat, 0, 1);
	while (window.isOpen())
	{
		smartSize x, y;
		if (page[0].mouse(x, y)) // true while the left button is held, with the element under it
			smartFor2D(i, j, 200, 100, plate) { if ((i - x) * (i - x) + (j - y) * (j - y) < 25) plate(i, j) = 1; };
		window.show(page);
	}
}
```
From the first `mouse(x, y)` on, the left button belongs to your program in this panel, and the right one still moves it. `page[0].mouse(x, y, -1)` needs no button. In a chart, use `double x, y` for the place on the axes. Ask for your keys with `window.pressed('N')` before `window.show(page)`, and the page leaves them alone.

An overview that leads to more pages: [recipe](2_recipes.md#start-with-an-overview-and-click-for-more).

## What goes wrong
| You see | Because |
|---|---|
| the picture does not change, or it flickers | the arrays were exchanged with `swap`. Use `page.update(now, next)` |
| "page[1] cannot be seen" | `page[0].span(2)` covers its place. Numbers count places, so the next panel is `page[2]` |
| "update needs as many arrays..." | the layer was made with other arrays, for example `line(y)` and then `update("line", x, y)` |
| garbage, or a crash | the array was freed before the page. Declare the arrays first, and then the page |
| the colors jump | no range was given: `image(a, "heat", smartHeat, 0, 1)` |
| nothing in 3D | the points are not between -1 and 1. Set `camera.radius` |

## Examples to start from
| Example | What it shows |
|---|---|
| [gallery.cu](../examples/gallery.cu) | every kind of panel, and views behind an overview |
| [heat.cu](../examples/heat.cu) | the shortest live simulation, with drawing |
| [contours.cu](../examples/contours.cu) | a map in meters, and a line across it |
| [volume.cu](../examples/volume.cu) | the same 3D data in three styles |
| [nbody.cu](../examples/nbody.cu), [particles.cu](../examples/particles.cu) | a scene with a chart next to it that says if it is right |
| [cfd.cu](../examples/cfd.cu), [fluid.cu](../examples/fluid.cu) | your own colors on a page |
| [pi.cu](../examples/pi.cu) | charts with logarithms |
| [record.cu](../examples/record.cu) | saving a simulation, and playing it back |
| [pipeline.cu](../examples/pipeline.cu), [fusion.cu](../examples/fusion.cu), [rivers.cu](../examples/rivers.cu) | whole pipelines |

The [flood](../examples/flood.cu), [ocean](../examples/ocean.cu) and [universes](../examples/universes.cu) examples draw with kernels of their own.
