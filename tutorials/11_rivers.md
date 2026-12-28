# 11. From terrain to rivers

Rain falls on a landscape. Where does it go? This program finds the rivers, the lakes, and the land that belongs to each river, about 50 times per second. So you can build a dam with the mouse, and watch the water find another way.

![The rivers of the Grand Canyon, and all layers of the pipeline that found them](../docs/rivers.png)

```
./build/riversExample                    # on a terrain that is made up
./build/riversExample N36W113.hgt        # on a real one
```
The complete program is [examples/rivers.cu](../examples/rivers.cu). You need lessons 1, 2 and 4. New here is a pipeline that is not a chain: it has **branches** and **joins**.

## The plan
```
elevation --+-- shade ------------------------------+
            +-- filled --+-- lakes -----------------+-- map
            |            +-- direction --+-- catchments
rain -------|----------------------------+-- water -- rivers
```
The elevation is read by four stages. The map reads five layers, of two types. In a chain, you would have to carry all of that along.

| Stage | Type | What it does |
|---|---|---|
| `shade` | `float` | light from the upper left |
| `filled` | `float` | fills every hollow until the water runs over |
| `lakes` | `float` | how deep is it? `filled` minus the elevation |
| `direction` | `int` | which of the 8 neighbours is the steepest way down? |
| `water` | `float` | the rain of all cells above |
| `rivers` | `float` | where there is much water |
| `catchments` | `int` | where does the water of this cell leave the map? |
| `map` | `uchar4` | all of it as a picture |

## Building it
`add` returns the layer that the stage makes. Other stages can read it:
```C++
smartPipeline<float> p;
auto land = p.input();
auto rain = p.input<float>("rain");                    // a second input

auto light = p.add("shade", shade, land, cell);        // cell is an extra argument
auto lakes = p.add("lakes", depth, filled, land);      // reads two layers
auto direction = p.add("direction", findDirection, filled, cell);
```
The kernel has its inputs first, then its output, then its extra arguments. **The type of the output is the type of the layer.** Here it is `int`:
```C++
smartCompute findDirection(smartView<float> filled, smartView<int, smartWrite> out, Cell cell)
```
If you connect a layer of `int` to a kernel that reads `float`, the program does not compile, and the message says why.

Stages with several rounds are functions. They get memory instead of views, and can start as many kernels as they like:
```C++
auto filled = p.add("filled", [](const smartMemory<float> &in, smartMemory<float> &out) { fill(in, out); }, land);
```
Then give it data and run it:
```C++
p.setInput(rain, rainfall);
p.run(elevation);
window.show(p.layer(map));
```

## Going down a river in 20 steps
How much water flows through a cell? The rain of all cells above it. One core would start at the highest cell and go down. On a GPU all cells work at the same time, so nobody can wait for the cells above.

The simple way: every cell gives its water to the next cell, again and again, until all of it has left the map. That takes as many rounds as the longest river has cells, thousands.

The fast way: after each round, every cell looks twice as far. First it sends its sum 1 cell down, then 2, 4, 8, 16...
```C++
atomicAdd(&newSum[next[c]], sum[c]); // several cells can flow into the same one
newNext[c] = next[next[c]];          // the next of my next
```
Now 20 rounds are enough for a river of a million cells. This trick is called **pointer doubling**. `catchments` uses it too, to find the end of every river.

## Is it right?
```
./build/riversExample check                 # or: check N36W113.hgt
```
It compares every cell with the best known methods for one core: the lowest cell first (priority flood), and down the rivers in order. On three made-up terrains, and on the Grand Canyon with 1.44 million cells, no cell is different. And all the rain that falls leaves the map.

## Looking inside
Press **P** in the window, then **A**: all layers at once, with their times. Click one to see it large. That is how you find the stage that is wrong, or slow: here `filled` takes most of the time, because water in a large hollow has to spread cell by cell. The made-up terrain has 0.8 million cells and takes about 18 ms on a TITAN RTX. The Grand Canyon in the picture takes 59 ms, 55 of them in `filled`.

`p.save("folder")` writes the same as files, and `pipeline.dot`, the plan for Graphviz: `dot -Tsvg pipeline.dot -o plan.svg`.

## You know GStreamer?
| GStreamer | Here |
|---|---|
| `a ! b ! c` | `p.add("b", b); p.add("c", c);` each reads the one before |
| `tee` | use a layer in two calls of `add` |
| `videomixer`, `compositor`, a muxer | a kernel that reads several layers |
| `appsrc` | `p.input<T>("name")`, `p.setInput(...)` |
| `appsink` | `p.layer(...)` |
| caps | the types of the kernel, checked by the compiler, and the shape: `p.add("small", {320, 240}, smaller)` |
| `valve`, or taking an element out | `p.enable("name", false)` |
| `gpu-id` in DeepStream | `p.useDevice("name", 1)` |
| `GST_DEBUG_DUMP_DOT_DIR` | `p.graph()` |
| `queue` | not needed on one GPU: the kernels wait in line by themselves |

What is different: a pipeline here has **no clock and no threads**. `run` handles one frame, and you call it again for the next. It does not read or decode video. In a GStreamer program, it would be one element: the frame comes in as GPU memory, and `smartBorrow(pointer, width, height)` gives it to the pipeline without a copy.

## Waiting, and several GPUs
A stage waits for the layers that it reads, by itself. Two more words, for the other cases:

* `p.sync();` before an `add`: that stage starts when **everything** before it is done. For functions that use something that the pipeline does not know, for example a file.
* `p.wait();` after `run`: your program waits until all GPUs are done.

`p.useDevice("filled", 1);` moves a stage to GPU 1. The data goes there and back by itself. Is it faster? Only if both GPUs have something long to do at the same time. Two equal branches of 9 ms became 1.4 times faster. This program would not: nearly all the time is in one stage.

## What it cannot do
* **No time.** It shows where the water goes, not how fast or how deep a river is. That needs a flow simulation, as in [lesson 7](7_flow.md).
* **All rain stays on the ground.** Nothing sinks in or dries up, and every hollow is full.
* **The elevation was measured from space.** The radar sees bridges and trees. A bridge looks like a dam, and makes a lake that does not exist.

## Try it
1. Build a dam across a large river. Where does it run over?
2. Press B for the catchments, and then W to dig a canal from one into the next.
3. Let it rain only on the left half: change `rain` in `main`. Which rivers stay?
4. Real terrain: SRTM elevation data is free. Files with 3601 x 3601 or 1201 x 1201 numbers and the ending `.hgt` work.
5. Add a stage that marks steep cells near rivers. It reads two layers, and `map` reads one more.
