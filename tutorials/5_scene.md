# 5. 3D

![Glow, surface, voxels, points and balls](../docs/tutorial_scene.png)

The program is [5_scene.cu](5_scene.cu). Run it with `./build/tutorialScene`. Drag to turn, scroll to zoom, and press 1 to 5.

There are two kinds of 3D data:

**A value at every place**, such as a temperature or a scan: `smartOwn<float>(48, 48, 48)`.
| | Shows |
|---|---|
| `showVolume(cloud, smartGlow)` | everything, high values shine |
| `showVolume(cloud, smartSurface, 0.5f)` | the surface where the value is 0.5 |
| `showVolume(cloud, smartVoxels, 0.5f)` | each element above 0.5 as a cube |

**A list of things with a position**, such as stars or balls: `float3` or `float4`.
| | Shows |
|---|---|
| `showPoints(points, values, 0.02f)` | small lights that shine through each other |
| `showBalls(points, values, 0.04f)` | solid balls that hide each other |

The scene goes from -1 to 1. For a larger one, set `window.camera.radius`. `x` goes to the right, `y` up and `z` to the viewer, before you turn it.

`smartDrawVolume`, `smartDrawPoints` and `smartDrawBalls` make the same pictures without a window, also on a server.

## Try it
1. Make the ring wobble: add `0.2f * sinf(4 * atan2f(z, x))` to `y`.

Next: [how a picture is made](6_graphics.md)
