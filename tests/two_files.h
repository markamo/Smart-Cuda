#pragma once
#include "smartCuda_lib/smartCuda_algorithms.h"
#ifdef SMART_TEST_WINDOW
#include "smartCuda_lib/smartCuda_window.h"
#endif

static smartCompute addShared(smartView<float, smartWrite> a, float v) { if (smartX() < a.size()) a[smartX()] += v; }

void addInSecondFile(smartMemory<float> &a);
smartMemory<int> keepInSecondFile();
size_t keptInSecondFile();
double sumInSecondFile(const smartMemory<float> &a);
float compareInSecondFile(smartMemory<float> &a);
