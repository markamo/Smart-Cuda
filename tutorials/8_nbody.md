# 8. Colliding galaxies, from the formula to the window

![Two galaxies before, during and after they meet](../docs/nbody.png)

This lesson builds a complete program: 16 384 bodies that all pull on each other. NVIDIA has a well-known sample of the same problem. The finished program is [examples/nbody.cu](../examples/nbody.cu), 186 lines with the window, the check and the benchmark.

```
./build/nbodyExample                 live. drag to turn, scroll to zoom, space pauses, R starts again
./build/nbodyExample 3000 .          3000 steps without a window, and 6 pictures
./build/nbodyExample benchmark       one CPU core, all cores, and the GPU
```

```
bodies ──► findPulls ──► move ──► window
  ▲        every body     speed, then position
  └───────────────────────┘
```

## Step 1: the formula
Every body pulls on every other one. The pull of body `j` on body `i` is

```
mass_j * d / (|d|² + softness²)^1.5        d: from i to j
```

Without `softness`, two bodies that nearly touch would pull with almost endless force and shoot away. With it, they pass through each other. That is right for galaxies, where a body stands for many stars.

## Step 2: the data
A body is a `float4`: `x`, `y`, `z` and the mass. Four numbers that are used together stay together in memory.
```C++
smartMemory<float4> bodies, speeds, pulls;   // empty for now
...
bodies = b; speeds = v;                      // from std::vector: allocates on the GPU, and copies
pulls = smartOwn<float4>(n);
```
Nobody has to free them. When the program starts again with R, `galaxies = Galaxies(n);` replaces all of them.

## Step 3: the pull on one body
A normal function, with a normal loop. `smartAnywhere` means that kernels and the CPU can call it:
```C++
smartAnywhere float4 pull(const float4 *bodies, smartSize n, smartSize i)
{
	const float4 me = bodies[i];
	float ax = 0, ay = 0, az = 0, energy = 0;
	for (smartSize j = 0; j < n; j++)
	{
		if (j == i) continue;
		const float4 other = bodies[j];
		float dx = other.x - me.x, dy = other.y - me.y, dz = other.z - me.z;
		float near = 1 / sqrtf(dx * dx + dy * dy + dz * dz + softness * softness);
		float strength = other.w * near * near * near;
		ax += dx * strength; ay += dy * strength; az += dz * strength;
		energy -= other.w * near;
	}
	return make_float4(ax, ay, az, energy * me.w);
}
```
It also adds up the energy. That costs almost nothing here, and step 6 needs it.

## Step 4: all bodies at the same time
```C++
smartCompute findPulls(smartView<float4> bodies, smartView<float4, smartWrite> pulls)
{
	smartSize i = smartX();
	if (i < bodies.size()) pulls[i] = pull(bodies.data(), bodies.size(), i);
}
...
smartLaunch(findPulls, n, bodies, pulls);
```
This is the whole step to the GPU. Every thread only reads `bodies` and writes its own place in `pulls`, so no thread can disturb another one.

## Step 5: moving
The simplest way is `position += speed * dt; speed += pull * dt;`. Do not use it: it adds energy in every step, and the galaxies slowly blow up. The leapfrog method costs the same and does not: half a step of speed, a step of position, new pulls, half a step of speed.
```C++
smartFor(i, n, bodies, speeds, pulls)
{
	speeds[i].x += pulls[i].x * dt / 2;    // and y, z
	bodies[i].x += speeds[i].x * dt;
};
smartLaunch(findPulls, n, bodies, pulls);
smartFor(i, n, speeds, pulls)
{
	speeds[i].x += pulls[i].x * dt / 2;
};
```
A loop is enough here, because the work for one body is short. Everything stays on the GPU.

## Step 6: is it right?
A simulation that looks good can be wrong. Energy can change from movement to position and back, but the sum must stay the same:
```C++
smartFor(i, n, bodies, speeds, pulls, each)
{
	float4 v = speeds[i];
	each[i] = 0.5 * bodies[i].w * ((double)v.x * v.x + (double)v.y * v.y + (double)v.z * v.z) + 0.5 * pulls[i].w;
};
return smartSum(each);
```
After 3000 steps it had changed by 0.007 %. Try `dt = 0.02f` and see how this number tells you that the steps are too long.

Note the `double`: 16 384 small numbers are added to large ones, and a `float` would lose them.

## Step 7: the window
```C++
smartWindow window(1400, 800, "Smart CUDA n-body");
smartPage page(3, 1);
page[0].span(2).points(galaxies.bodies, galaxies.galaxy, 0.008f, "galaxies");
page[2].title("Is it right? The energy must stay").axes("step", "changed by (%)").line(step, change, "energy");
while (window.isOpen())
{
	galaxies.step(3);                      // the page shows what is in the arrays now
	/* add the energy to step and change */
	page.update("energy", step, change);   // vectors are copied, so give them again
	window.show(page);
}
```
`points` takes the `float4` as it is. The second array chooses the color: which galaxy a body comes from.

## Step 8: is it fast?
The same `pull` function in three places, measured with `smartBenchmark`, which also checks that the results are the same:

| One step with 8192 bodies, 67 million pulls | Time | |
|---|---|---|
| `for`, one core | 615 ms | |
| `smartForOn(smartCores, ...)`, 24 threads | 61 ms | 10 times faster |
| `smartLaunch`, TITAN RTX | 1.9 ms | 322 times faster |

The computer was also busy with other work, so the CPU could be somewhat better.

With 16 384 bodies a step takes 2.8 ms: about 96 billion pulls in a second. The time grows with the square of the number of bodies. For millions of them you need another method, which treats a far group of bodies as one (Barnes-Hut).

## When it goes wrong
| You see | Look at |
|---|---|
| Bodies shoot away | `softness` is too small, or `dt` too large |
| Everything slowly grows | the order of speed and position in step 5 |
| `not a number` everywhere | a division by 0. `smartMeasure(array).bad` counts them |
| It is slow | build with `-DCMAKE_BUILD_TYPE=Release`: else every index is checked |

## Try it
1. Give one galaxy the opposite direction of rotation. Which one keeps its arms?
2. Add a third galaxy.
3. Color the bodies by their speed: fill `galaxy` in a `smartFor`.

Next: [an ocean](9_ocean.md)
