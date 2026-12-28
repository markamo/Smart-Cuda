# 6. A complete graphics pipeline

`window.showVolume` draws for you. This tutorial shows what happens inside such a function, by writing one from the beginning: from numbers to a landscape with sunlight, shadows and mist. Every stage is a normal kernel, and its result is a normal array that you can look at.

![The land, the distance, the light, and the picture](../docs/tutorial_graphics.png)

The program is [6_graphics.cu](6_graphics.cu). Run it with `./build/tutorialGraphics`. Drag to turn, scroll to zoom, and press 1 to 4 to look at a stage.

```
time ──► makeLand ──► findDistance ──► findLight ──► color ──► window
          heights      how far each     how bright    uchar4
          256 x 256    pixel sees       it is there   picture
```

## Stage 1: the data
`makeLand` fills a 2D array with heights: large hills, with smaller hills on top. In your own program this is your simulation or your measurement.

## Stage 2: the camera
A camera has a position and three directions: right, up and forward. Each pixel looks a little to the side of `forward`:
```C++
unit(forward + right * x + up * y)
```
This line from the eye through the pixel is called a ray. Turning the scene means turning the three directions. The data does not move.

## Stage 3: what does each pixel see?
`findDistance` walks along the ray in small steps until it is under the land. Then it halves the last step 8 times to find the exact place. The result is one number for each pixel: how far it sees. This is a depth buffer.

There are two ways to draw 3D:
* **For each pixel, find what it sees.** This program does it, and so does `showVolume`.
* **For each thing, find its pixels.** `showBalls` does it. When two balls want the same pixel, the closer one must win, whatever the order. It puts the distance and the color in one 64-bit number, with the distance in the high half, and uses `atomicMin`.

## Stage 4: light
* **Direction:** the normal is the direction that points straight out of the land. The more it faces the sun, the brighter it is: `dot(normal, sun)`.
* **Shadow:** walk again, now from the land to the sun. If something is in between, there is no sunlight.
* **Sky:** a little light comes from everywhere, so shadows are not black.

## Stage 5: color
`color` chooses water, grass, rock or snow by the height, multiplies it with the light, and mixes in the sky far away. The square root at the end is needed because a screen shows half of the number much darker than half as bright.

## To the screen
`window.show(picture)` writes the picture to memory that belongs to the window. If the GPU that computes is also the one that draws the screen, the data never goes through the CPU.

## When it looks wrong
Look at the stages one by one, from the first. Press 1 to 4, or save them all: `./build/tutorialGraphics .`. If the distance is right and the light is not, the mistake is in `findLight`.

## Try it
1. Let the sun move with the time.
2. Add a ball: in `findDistance`, also find where the ray meets it, and keep the closer one.
3. Move the land with your own data, such as the fluid of the [fluid example](../examples/fluid.cu).

Next: [simulating flow](7_flow.md)
