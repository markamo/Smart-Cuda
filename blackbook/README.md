# The Smart CUDA Blackbook

Everything about Smart CUDA in one place, to look things up. Also as one file: **[Smart-CUDA-Blackbook.pdf](Smart-CUDA-Blackbook.pdf)**.

| | |
|---|---|
| [1. Cheat sheet](1_cheat_sheet.md) | The whole library on a few pages |
| [2. Recipes](2_recipes.md) | "I want to...": about 50 short solutions to copy |
| [3. Reference](3_reference.md) | Every name, with its limits |
| [4. The same program three times](4_three_ways.md) | Plain CUDA, Thrust and Smart CUDA side by side: a dictionary, and six live programs |
| [5. How it works inside](5_inside.md) | What happens behind your back |
| [6. Speed and mistakes](6_speed_and_mistakes.md) | What costs time, what goes wrong, and what the messages mean |
| [7. From v0.2 to v0.3](7_from_v0.2.md) | For programs with `smartArray` and `smartArrayWrapper`: old and new side by side |
| [8. Graphics](8_graphics.md) | Charts, maps, 3D views and pipelines as pictures, live or saved |

New here? Start with the [tutorials](../tutorials/README.md). They explain one thing after the other. This book is for afterwards.

**Is it correct?** The C++ blocks of chapters 1, 2, 3, 6, 7 and 8 are compiled and run as a test, on the GPU and on the CPU, and the programs of chapter 4 must draw the same pictures. Short pieces inside of tables and sentences are not tested.
```
ctest --test-dir build -R "blackbook|live"
```
To make the PDF again: `python3 make_pdf.py`. It needs pandoc and XeLaTeX.

This book is for version 0.3.4.
