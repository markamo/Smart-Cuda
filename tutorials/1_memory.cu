// Tutorial 1: memory. See 1_memory.md
#include "smartCuda_lib/smartCuda_030.h"

// uses memory that belongs to someone else
static float lastOf(float *gpuPointer, int n)
{
	auto borrowed = smartBorrow(gpuPointer, n); // not freed at the end
	return borrowed.get(n - 1);
}

int main()
{
	std::vector<float> numbers = {1, 2, 3, 4, 5, 6};

	auto a = smartOwn<float>(6);      // on the GPU, all 0, freed at the end of main
	a = numbers;                      // CPU to GPU
	auto b = smartOwn<float>(3, 2);   // 3 wide, 2 high
	b = a;                            // GPU to GPU. 6 elements in both
	printf("b(2, 1) = %g\n", b.get(2, 1));

	a.slice(0, 2) = a.slice(4, 2);    // copies the last two elements over the first two
	numbers = a.toVector();           // GPU to CPU
	printf("a = %g %g %g %g %g %g\n", numbers[0], numbers[1], numbers[2], numbers[3], numbers[4], numbers[5]);

	printf("last = %g\n", lastOf(a.data(), 6));

	auto kept = smartKeep<float>(100); // stays until someone cleans it
	printf("kept: %d\n", (int)smartKeptCount());
	kept.clean();
	printf("kept: %d\n", (int)smartKeptCount());
}
