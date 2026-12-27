# Tasks
Write one complete program for each task: t01.cu to t10.cu. Each has its own main(), takes no input, exits with 0, and prints exactly the requested lines and nothing else. The computation must be done on the GPU in kernels unless the task says otherwise. No memory may be leaked or freed twice. Two GPUs are available.

t01. float arrays x and y with 1000003 elements, x[i] = i % 1000, y[i] = i % 7, filled on the CPU. Compute z = 3x + y on the GPU. Print the sum of z, added up on the CPU in double, as "%.0f".

t02. Heat on a 200 (x) by 120 (y) float grid, all 0 except cell (100, 60) = 1000. Each step: new = old + 0.2 * (left + right + up + down - 4 * old) for inner cells; border cells stay 0. After 500 steps print the cells (100,60), (50,60) and (110,70), each on its own line as "%.4f".

t03. An int array of 2000 elements with value i, on the CPU. Square the first half on GPU 0 and the second half on GPU 1. Then copy the result of GPU 1 directly to GPU 0 and join both halves there in one array of 2000. On GPU 0 subtract i from each element i. Print the sum as a 64-bit integer, added up on the CPU.

t04. A 3D int volume of 64 (x) by 48 (y) by 32 (z), value = x + 64 * (y + 48 * z), in one GPU array. Copy only the plane z = 10 into a separate 2D GPU array, multiply it by 3 there, and copy it back into the volume. Print the sum of plane z = 10 of the volume, then the sum of the whole volume, on two lines, as 64-bit integers.

t05. Write a function void soften(float* d_image, int w, int h, float amount). d_image is GPU memory that belongs to the caller. The function replaces each pixel by the average of the 3 x 3 pixels around it (coordinates outside the image are clamped to the edge), plus amount. It needs its own temporary GPU memory. In main, allocate a 100 by 80 image with plain cudaMalloc, fill it with pixel (x, y) = (x * y) % 17, call soften 5 times with amount 0.5, print pixel (0,0) and pixel (50,40) on two lines as "%.3f", and free the image with cudaFree.

t06. Game of Life on a 64 by 64 grid that wraps around at the edges. Start with live cells (x,y): (1,0) (2,1) (0,2) (1,2) (2,2) and (31,30) (32,30) (30,31) (31,31) (31,32). Print the number of live cells after 100 generations and after 200 generations, on two lines.

t07. Histogram: 1000000 unsigned int values v[i] = (i * i + 7 * i) % 256, with the arithmetic in 64-bit. Count them on the GPU into 16 bins (bin = v / 16). Print the 16 counts on 16 lines.

t08. A stream of 50 frames, f = 0 to 49. Frame f is a CPU std::vector<int> of 1000 + 137 * f elements with value (i * f) % 101. Send each frame to the GPU and square all its elements there. A GPU array "best" of 1000 ints, starting at 0, keeps for each i < 1000 the largest squared value seen so far. Copy each squared frame back to the CPU and add up everything. Print the total of all squared frames, then the sum of "best" after the last frame, on two lines, as 64-bit integers.

t09. 100000 ints v[i] = (i * 7919LL) % 100003. Sort them on the GPU, in any way you like. Print the 10th smallest, the element at position 50000 (counting from 0) and the largest, on three lines.

t10. First try to allocate an absurd amount of GPU memory: 2^50 bytes. This must fail without ending the program: print "too big". Then allocate 1000 ints on the GPU, set each to 5 in a kernel, and print their sum.
