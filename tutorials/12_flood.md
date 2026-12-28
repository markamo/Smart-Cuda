# 12. A flood in 3D

A dam breaks above a town. How long until the water comes, how deep will it be, and where is it safe? This program computes it on 1.5 million cells, and you fly over it while it happens.

![A valley with a dam, the flood in the town, and when the water came](../docs/flood.png)

```
./build/floodExample                     # a valley with a dam and a town
./build/floodExample N36W113.hgt         # real terrain, from an SRTM elevation file
./build/floodExample check               # is it right?
```
Press **X** to break the dam. The complete program is [examples/flood.cu](../examples/flood.cu). [Lesson 11](11_rivers.md) finds where water goes in the end. This one computes how it gets there. You need lessons 1, 2 and 4, and [lesson 7](7_flow.md) helps.

| Keys | |
|---|---|
| W A S D, Q E, left mouse button | fly, down and up, look around. Shift is faster |
| right mouse button | builds a dam, from one hillside to the other. It is as high as the place where you begin |
| G | the right button digs a canal instead |
| F, X, C | fill all lakes, break all dams, start again |
| R, O | heavy rain, and a river that starts under the mouse |
| 1 to 5 | water, depth, speed, the largest depth, when the water came |
| space, comma, point | pause, slower, faster |

## The idea
Water in a valley is much wider than it is deep. So each cell needs only three numbers: how deep the water is, and how much of it moves right and down. With the height of the ground, that is one `float4`.

These are the **shallow water equations**. In words, for each cell and each step:

1. The new depth is the old one, plus what flows in, minus what flows out.
2. The water gets faster if it is pushed: by higher water beside it, or by a slope.
3. The ground slows it down. Shallow water more than deep water.

## What flows between two cells
The whole method is one question: two cells meet at a face, with different depths and speeds. What flows through?

That is a tiny dam break, and it has a known answer. `flow` uses a short version of it, called **HLL**: it takes the fastest waves to both sides, and the average between them.
```C++
f.mass = (last * ql - first * qr + first * last * (b - a)) / (last - first);
```
Both cells compute the same flux for the face between them. What leaves one enters the other, so no water is lost.

## The trap: a lake that starts to move
The simple version has a famous mistake. Take a lake on uneven ground. The water is level, so nothing should happen. But the depths are different, so the push of the water is too, and the program makes waves out of nothing.

The push of the ground must cancel it exactly. That works if the ground *at the face* is chosen well:
```C++
const float z = fminf(fmaxf(l.z, r.z), fminf(l.h + l.z, r.h + r.z)); // Chen and Noelle, 2017
```
The second half is for the opposite case: a thin film of rain on a steep hill. Without it, the water would run down too slowly.

## How long is a step?
No wave may cross more than half a cell in one step, or the result explodes. After the dam breaks, the waves are fast, and later slower. So each step needs the fastest wave of the whole map.

Asking for it with `get` would let the CPU and the GPU wait for each other, thousands of times per second. Instead, **the numbers stay on the GPU**: each step measures the fastest wave with `atomicMax`, and the next one reads it.
```C++
if (bits > largest) atomicMax(&largest, bits);
```
The question before it is important. Atomics on one place are slow, and nearly all threads have a smaller number.

## Is it right?
```
good   dam break onto wet ground, compared with the exact solution: 0.62 % off with 500 cells, 0.20 % with 2000
good   dam break onto dry ground, compared with the exact solution: 0.81 % off with 500 cells, 0.28 % with 2000
good   a lake between hills stays at rest: fastest 0.06 mm/s, moved 0.004 mm in 5000 steps
good   a wave between hills loses no water: 5e-06 % different after 5000 steps, 334 s
good   rain on a slope, compared with Manning: depth 4.1 % off with cells of 4 m, 100.13 % of the rain runs off
good   rain on a slope, compared with Manning: depth 3.7 % off with cells of 1 m, 98.74 % of the rain runs off
```
Each line catches another kind of mistake. The dam breaks (Stoker 1957, Ritter 1892) test the waves, the lake tests the ground, the wave tests the bookkeeping, and the rain tests friction. More cells must give a smaller error: if they do not, something is wrong, even if the error looks small.

## Drawing it
There are no triangles. The kernel `draw` runs once for each pixel and follows a ray:

1. Go forward. High above the ground, the steps are long. Close to it, they are short.
2. Below the ground or the water? Then go back in halves, to find the exact place.
3. From there, a second ray to the sun. If a hill is in the way, it is shadow.
4. Color it: grass, rock, mud where the flood was. Water mirrors the sky when you look along it, and is clear when you look down.

The simulation and the picture use the same memory. Nothing goes through the CPU, and the lesson has no code for that, because there is none.

The mouse works the other way around. The kernel writes down where the ray of its pixel hit the ground, and that is where your dam is built.

## What it cannot do
* **It is not for real decisions.** Those need measured river beds, calibration with past floods, and an approved model. Elevation from space sees the surface of the water, not the river bed, and it has errors of several meters.
* **The dam disappears in one moment.** Real ones break open over minutes or hours, so this is the worst case.
* **Only one layer of water.** No water under bridges, no pipes, no waves that break. Houses are part of the ground, and stay.
* **Nothing sinks into the ground**, and the water carries no mud or trees.
* The files of real terrain have cells of 90 m here. A narrow river is thinner than that.

## Try it
1. Break the dam and press 5. How many minutes does the town have?
2. Press C, and build a second dam between the first one and the town. Does it help, or does it only take longer?
3. Dig a canal around the town (G) before you break the dam.
4. Change `roughness` from 0.03 to 0.1, a valley full of trees. How much later does the water come?
5. Let the dam break slowly: lower it a little in every frame, instead of all at once.
