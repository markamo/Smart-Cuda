// A program of two files, which both include everything: it must link, and both must share the same state.
#include "two_files.h"

int main()
{
	auto a = smartOwn<float>(100);
	smartFor(i, 100, a) { a[i] = (float)i; };
	addInSecondFile(a);                       // a kernel there
	smartLaunch(addShared, a.size(), a, 1.0f); // the same kernel in both files
	const bool numbers = a.get(0) == 12 && a.get(99) == 111;

	auto kept = keepInSecondFile();
	const bool shared = smartKeptCount() == 1; // kept there, counted here
	kept.clean();
	const bool cleaned = smartKeptCount() == 0 && keptInSecondFile() == 0;

	const double sums = smartSum(a) - sumInSecondFile(a);
	const float changed = compareInSecondFile(a);

	printf("numbers %d, kept %d, cleaned %d, sums %d, compare %d\n", numbers, shared, cleaned, sums == 0, changed == 2);
	const bool good = numbers && shared && cleaned && sums == 0 && changed == 2;
	printf(good ? "All tests with two files passed\n" : "FAILED\n");
	return good ? 0 : 1;
}
