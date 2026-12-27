# 4. A live window

![A ripple, with axes and a label](../docs/tutorial_ripple.png)

The program is [4_window.cu](4_window.cu). Run it with `./build/tutorialWindow`. Hold the left mouse button to move the drop, press space for contours, and Escape to close.

Every live program has the same loop: compute, then show.
```C++
while (window.isOpen())
{
	smartLaunch(ripple, water.shape(), water, x, y, time);
	window.show(water, -1, 1);       // -1 is black, 1 is yellow
}
```
Without `-1, 1` the smallest and largest values are used, and the colors change whenever they do.

## What you can add
| | |
|---|---|
| `window.axes("x (cm)", "y (cm)", 0, 20, 0, 20)` | names, numbers and a color bar |
| `window.label(x, y, "drop")` | text at a position in the data |
| `window.showContours(water, 6)` | lines between 6 levels |
| `window.mouse(i, j)` | the element under the mouse, while the button is held |
| `window.scroll()` | how far the mouse wheel was turned |
| `window.pressed(GLFW_KEY_SPACE)` | true once for each time the key is pressed |
| `window.show(picture)` | your own colors, from `smartMemory<uchar4>` |
| `window.saveWindow("a.png")` | a picture of all of it |

## Try it
1. Add a second drop, so that the waves meet.

Next: [3D](5_scene.md)
