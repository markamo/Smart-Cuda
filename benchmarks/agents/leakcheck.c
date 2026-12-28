#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
static long live=0, bad=0;
#define REAL(n) static int(*r)(); if(!r) r=(int(*)())dlsym(RTLD_NEXT,n)
int cudaMalloc(void**p,size_t s){REAL("cudaMalloc");int e=((int(*)(void**,size_t))r)(p,s);if(!e&&s)live++;return e;}
int cudaMallocHost(void**p,size_t s){REAL("cudaMallocHost");int e=((int(*)(void**,size_t))r)(p,s);if(!e&&s)live++;return e;}
int cudaHostAlloc(void**p,size_t s,unsigned f){REAL("cudaHostAlloc");int e=((int(*)(void**,size_t,unsigned))r)(p,s,f);if(!e&&s)live++;return e;}
int cudaFree(void*p){REAL("cudaFree");int e=((int(*)(void*))r)(p);if(p){if(e)bad++;else live--;}return e;}
int cudaFreeHost(void*p){REAL("cudaFreeHost");int e=((int(*)(void*))r)(p);if(p){if(e)bad++;else live--;}return e;}
__attribute__((destructor)) static void end(void){char*f=getenv("LEAK_OUT");if(f){FILE*o=fopen(f,"w");if(o){fprintf(o,"%ld %ld\n",live,bad);fclose(o);}}}
