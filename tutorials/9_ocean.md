# 9. An ocean, from wind to light

![An ocean at sunset. Below: the waves, the surface, and where the water is pushed together](../docs/ocean.png)

This lesson builds a complete program: an ocean made of 262 144 waves, added up by an FFT for every frame. NVIDIA has a well-known sample of the same idea (oceanFFT), which follows a method of Jerry Tessendorf. The finished program is [examples/ocean.cu](../examples/ocean.cu).

```
./build/oceanExample                 live. drag to look around, scroll to go up and down, up and down keys change the wind
./build/oceanExample .               a picture of every stage
./build/oceanExample check           compares it with the theory of waves
./build/oceanExample benchmark       the FFT of the program, and cuFFT
```
While it runs, press 1 for the ocean, 2 for the heights and 3 for the waves before the FFT.

```
wind ──► makeWaves ──► moveWaves ──► FFT ──► makeSurface ──► drawOcean ──► window
         once          the waves     heights  sharp crests,   uchar4
         512 x 512     at this time           foam            picture
```

## The idea
A sea is a sum of many simple waves, long and short, in many directions. Each wave is easy: a cosine that moves with a constant speed. But 262 144 waves at 262 144 places are 69 billion cosines for each frame. The FFT gives the same sum in 18 short passes.

So the program never moves water. It stores one arrow (a `float2`, a complex number) for each wave: its length is the height of the wave, its angle is where the wave is now.

## Step 1: which waves does the wind make?
Pierson and Moskowitz measured this in 1964 for seas where the wind had blown for a long time. `energyOf` is their formula. Strong wind makes longer and higher waves.
```C++
smartLaunch(makeWaves, start.shape(), start, wind, seed);
```
Each wave gets this height times a random number, and a random angle. A normal random generator makes one number after the other, which threads cannot share. So `random(x, y, seed)` mixes the bits of the position: every thread makes its own numbers, and the same seed gives the same sea.

## Step 2: time
In deep water, a wave with wave number `k` (2 pi divided by its length) turns with the frequency `sqrt(gravity * k)`. So long waves are faster than short ones, and that is what makes it look like water. `moveWaves` turns each arrow by this angle. It starts from time 0 in every frame, so errors do not add up.

A height is a normal number, not a complex one. That works out if every wave has a partner with the opposite direction, which is the `back` in the kernel.

## Step 3: the FFT
Use the library if there is one. It takes the pointer of a `smartMemory`, like any CUDA library:
```C++
cufftPlan2d(&plan, n, n, CUFFT_C2C);
cufftExecC2C(plan, waves.data(), waves.data(), CUFFT_INVERSE);
```
The program also has an FFT of its own, `fftPass`, for computers without a GPU, and to show how it works. One pass combines pairs of results. After the first pass each number is a sum of 2 waves, then of 4, then of 8. After 9 passes along x and 9 along z, it is the sum of all.
```C++
for (smartSize done = 1; done < n; done *= 2)
{
	smartLaunch(fftPass, {n / 2, n}, waves, other, done, direction == 0);
	swap(waves, other);
}
```
A thread cannot write its result where another one still has to read. So a pass writes to a second array, and `swap` exchanges the two without copying.

| 512 x 512 waves, TITAN RTX | |
|---|---|
| the FFT of the program | 0.19 ms |
| cuFFT | 0.023 ms, 8 times faster |

That is the usual lesson: write it once to understand it, then use the library.

## Step 4: sharp crests
A sum of cosines looks like soft hills. Real water also moves sideways, towards the crests. So there is a second FFT for this movement. Both directions, x and z, fit in one: x in the first number of each `float2`, z in the second one.

`makeSurface` then asks for every place: which water arrives here? It guesses, looks how far that water moved, and corrects the guess, 5 times.

It also computes how much the water is pushed together. Where that is strong, waves break, and the picture gets white foam. With normal wind there is little of it.

## Step 5: light
This is the method of [lesson 6](6_graphics.md): a ray for each pixel, which walks until it is under the water. New here:

* **Long steps where nothing can be hit.** The step is half of the height above the water.
* **Mirror or window?** Water reflects 2 % of the light if you look straight down, and almost all of it if you look along the surface. This is why the sea is dark at your feet and bright at the horizon. Without this one line (`reflected`), it looks like plastic.
* **Far away, use the average.** One pixel then covers many small waves. Taking just one of them makes the picture flicker.
* **The ocean repeats** every 400 m. From high above, you can see it.

## Step 6: is it right?
`./build/oceanExample check` compares it with what is known:

| Check | Result | Should be |
|---|---|---|
| A single wave of 1 m after 7.3 s, largest error | 0.0000009 m | 0 |
| How much sharper the crest of this wave is than its valley, after step 4 (skewness) | 0.0969 | 0.0972 |
| Own FFT and cuFFT, largest difference | 0.0000005 m | 0 |
| Wave height with 6 m/s of wind | 0.765 m | 0.771 m |
| Wave height with 8 m/s of wind | 1.367 m | 1.370 m |
| Wave height with 10 m/s of wind | 2.153 m | 2.141 m |

The wave height is the average of 64 random seas, before step 4. It should be `0.21 * wind² / gravity`, which follows from the measurements of Pierson and Moskowitz.

What it is **not**: there is no shore, no ground, no ship that makes waves, and no breaking. The waves pass through each other without any effect. The check covers the heights and the speed of the waves, not the colors.

A frame of 1280 x 720 pixels takes 1.4 to 2 ms on a TITAN RTX, without showing it.

## Make it a program of your own
Copy `ocean.cu` to a new folder, next to a clone of this repository, and add this `CMakeLists.txt`:
```CMake
cmake_minimum_required(VERSION 3.18)
project(MyOcean LANGUAGES CXX CUDA)
add_subdirectory(Smart-Cuda)                       # the folder of the clone
add_executable(ocean ocean.cu)
target_link_libraries(ocean PRIVATE smartCudaWindow) # or smartCuda, without a window
target_compile_features(ocean PRIVATE cxx_std_17 cuda_std_17)
```
```
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build && ./build/ocean
```
It then uses its own FFT. For cuFFT, add `find_package(CUDAToolkit)`, link to `CUDA::cufft`, and define `OCEAN_CUFFT`.

## Try it
1. Turn the wind: use `kx * cosf(a) + kz * sinf(a)` instead of `kx` in `energyOf`.
2. Let the sun set slowly.
3. Put a ball in the water: its height is `heightAt(surface, x, z)`, and its normal tells how it tilts.
4. Add a second, longer swell from another direction to `makeWaves`.
