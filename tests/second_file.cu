#include "smartCuda_lib/smartCuda.h"

int sumFromSecondFile(int* d, int n)
{
	int* r = smartArray<int,smartDevice>(1);
	int out = -1;
	smartBlockReduceSUM(d, r, n);
	smartCopyDevice2Host(&out, r, 1);
	smartFree(r, smartDevice);
	return out;
}
