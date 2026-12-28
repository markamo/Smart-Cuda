# 1. Memory

A GPU has its own memory. A program copies data to it, computes there, and copies the result back. In CUDA you do each of these by hand, and you must remember to free everything. Here the memory knows who frees it, and `=` copies.

The program is [1_memory.cu](1_memory.cu). Run it with `./build/tutorialMemory`:
```
b(2, 1) = 6
a = 5 6 3 4 5 6
last = 6
kept: 1
kept: 0
```

## Who frees it?
| | Freed | Use it for |
|---|---|---|
| `smartOwn<float>(n)` | at the end of the scope | almost everything |
| `smartKeep<float>(n)` | when you call `clean()` | memory that must live longer than the function |
| `smartBorrow(pointer, n)` | never | memory that belongs to other code |

## Copying
`a = b` copies, wherever `a` and `b` are. The number of elements must be the same, or you get an error with an explanation.

**A copy is a snapshot. A borrow is the live state.** After `b = a`, changing `a` does not change `b`. A `slice` or a `borrow()` always shows the current values, and must not be used after the original is gone.

| | |
|---|---|
| `auto x = a.borrow();` | live, and you can change it. A part: `a.slice(start, count)` |
| `auto x = a.peek();` | live, but read-only |
| `auto x = a.copy();` | a snapshot, as a new array |
| `b = a;` | a snapshot, into an array that exists |

## Try it
1. Make `b` 4 wide. What does the error say?
2. Remove `kept.clean()`. The program tells you at the end where the memory was made.

Next: [kernels and loops](2_kernels.md)
