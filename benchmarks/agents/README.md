# Does Smart CUDA help AI agents write CUDA code?

Eight agents each wrote the ten programs in [tasks.md](tasks.md) without compiling or running anything. Four used Smart CUDA v0.3 with [AGENTS.md](../../AGENTS.md), and four used plain CUDA. Both sides could use Thrust. On each side there were three Claude Haiku agents and one Claude Sonnet agent. The tasks and expected answers were fixed before the first run.

| December 2026, CUDA 12.0 | Smart CUDA | Plain CUDA |
|---|---|---|
| Correct at the first attempt, no leaks | 40 of 40 | 40 of 40 |
| Code lines per program, average | 35 | 52 |
| Characters per program, average | 866 | 1658 |
| Raw CUDA memory and device calls per program | 0.2 | 5.2 |
| Compile time of tasks 1 and 2 (one program each) | 5.4 s | 2.8 s |

**Result: no difference in correctness.** The tasks were too easy to show one. The agents had never seen the library, and one page was enough for them to use it without mistakes. Their code was about half as long, but it took about twice as long to compile. (Since then, compiling small programs has become about 40% faster.)

Limits: a small test, written by the makers of the library, with tasks about memory and data movement.

To check your own programs: `python3 check.py DIR`, with t01.cu to t10.cu in DIR. It needs two GPUs.
