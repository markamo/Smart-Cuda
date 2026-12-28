# 7. Simulating flow (CFD)

![Vortices behind a cylinder](../docs/cfd.png)

CFD, computational fluid dynamics, computes how air and water move. The program is [examples/cfd.cu](../examples/cfd.cu). Run it with `./build/cfdExample`, and hold the left mouse button to draw your own obstacles.

## The method
The lattice Boltzmann method suits a GPU well, because a cell only needs its neighbours. Each cell has 9 numbers: how much fluid stays, and how much moves to each of the 8 neighbours. One step is:
1. **Move:** collect what arrives from the neighbours. What would come out of a wall is what went into it, turned around.
2. **Mix:** the 9 numbers move a little towards their balance. The faster they do, the thinner the fluid.

Two things keep the numbers from exploding when you draw a large obstacle. Where the fluid is sheared strongly, it is made a little thicker, for the eddies that are smaller than a cell (the Smagorinsky model). And before the exit on the right there is a strip of thicker fluid, where vortices calm down. Do not measure anything in that strip.

All of it is one kernel, `stream`. The speed at a place is the sum of the 9 numbers times their directions.

## What decides the flow
Only the Reynolds number: `speed * size / viscosity`. At 20 the flow behind a cylinder is steady. At 200 it sheds vortices, first on one side, then on the other.

Keep the speed at about 0.1 cells for each step or less, because the method assumes it is much slower than sound (0.58). For a higher Reynolds number, use more cells.

## Is it right?
A nice picture proves nothing. `./build/cfdExample check` compares two cases with published results:

| Reynolds number | Case | Compared with | Difference |
|---|---|---|---|
| 100 | A box with a moving lid, 128 x 128 cells, the speed at 11 heights | Ghia, Ghia and Shin, 1982 | at most 0.54 % of the speed of the lid |
| 150 | How often a cylinder sheds vortices | the formula of Roshko, 1953 | 3.5 % |

The cylinder is only 30 cells wide, so its edge has steps, and other cylinders above and below are not infinitely far away. That can explain a part of the difference.

On a TITAN RTX, 800 x 300 cells take 0.04 ms for each step: about 6 billion cells in a second.

## What it is good for
* Learning, prototypes, live demonstrations and 2D studies at low Reynolds numbers.
* **Not** a replacement for OpenFOAM or a commercial program. The turbulence model is the simplest one and is not checked here. There is no 3D, no grid that follows a curved surface, no heat and no shock waves. Check your own case against a known result before you trust it.

The [fluid example](../examples/fluid.cu) uses another method. It is made to look good, and loses speed over time, so do not use it for numbers.

## Try it
1. Change the Reynolds number in `main` from 200 to 20.
2. Draw a wing with the mouse.

Next: [colliding galaxies, from the formula to the window](8_nbody.md)
