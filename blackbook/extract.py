#!/usr/bin/env python3
"""Turns every C++ block of the blackbook into one test program, so that the book cannot be wrong without anyone noticing.

    python3 extract.py output.cu
    python3 extract.py --update     copies the programs of chapter 4 from their files again

A comment before a block can say how to test it. It is not visible on the page:

    <!-- code: window          options: window, gpu, cufft, gpus2 (needs two GPUs), throws=some words of the error
    std::vector<float> a(10);  what the block needs
    ---
    CHECK(a[0] == 1);          what must be true after it
    -->
"""
import glob, os, re, sys

here = os.path.dirname(os.path.abspath(__file__))
WORDS = r'^(smartCompute|smartAnywhere|struct|class|template|__global__|__device__|void|float|double|int|bool|std::vector<.*?>|smartMemory<.*?>)\b'

def split(lines):
    """functions and types go outside of the function that is tested, everything else inside. line numbers are kept"""
    outside, inside, i = [], [], 0
    while i < len(lines):
        number, line = lines[i]
        following = lines[i + 1][1] if i + 1 < len(lines) else ''
        kind = re.match(r'^(struct|class|template)\b', line)
        starts = re.match(WORDS, line) or re.match(r'^(std::vector|smartMemory)<', line)
        whole = line.rstrip().endswith(('}', '};')) and '{' in line
        if line.startswith('const int ') and following.startswith(('smartCompute', 'smartAnywhere')): # a constant for the kernel below
            outside.append(lines[i])
            i += 1
        elif starts and (kind or (' = ' not in line.split('{')[0] and '(' in line and ';' not in line.split('{')[0])) and (whole or following.startswith('{') or following.startswith(('struct', 'smartCompute', 'smartAnywhere', 'class'))):
            while True:
                outside.append(lines[i])
                done = (whole and lines[i][1] is line) or lines[i][1].startswith('}')
                i += 1
                if done or i == len(lines): break
        else:
            if not line.startswith('#include'): inside.append(lines[i])
            i += 1
    return outside, inside

def written(lines, name):
    out, last = [], None
    for number, line in lines:
        if number != last: out.append(f'#line {number} "{name}"')
        out.append(line)
        last = number + 1
    return '\n'.join(out) + '\n'

def files(update):
    """blocks after <!-- file: path --> are copies of a file. are they still the same?"""
    old = []
    for path in sorted(glob.glob(os.path.join(here, '[0-9]*.md'))):
        text = open(path).read()
        def copy(m):
            now = open(os.path.join(here, m.group(1))).read().rstrip('\n') + '\n'
            if now != m.group(2): old.append(f'{os.path.basename(path)} has an old copy of {m.group(1)}')
            return f'<!-- file: {m.group(1)} -->\n```cpp\n{now}```'
        new = re.sub(r'<!-- file: (\S+) -->\n```cpp\n(.*?)```', copy, text, flags=re.S)
        if update and new != text: open(path, 'w').write(new)
    return old

def main():
    out = ['''// made by blackbook/extract.py. do not change it here
#include "smartCuda_lib/smartCuda_window.h"
#include "smartCuda_lib/smartCuda_algorithms.h"
#include "smartCuda_lib/smartCuda_record.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include <string>
#ifdef SMART_CUDA
#include "smartCuda_lib/smartCuda.h" // v0.2, for chapter 7
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#endif
#ifdef BLACKBOOK_CUFFT
#include <cufft.h>
#endif
static int wrong = 0;
#define CHECK(x) do { if (!(x)) { printf("WRONG %s:%d: %s\\n", __FILE__, __LINE__, #x); wrong++; } } while (0)
#define NEAR(a, b, d) do { const double left = (a), right = (b); if (!(fabs(left - right) <= (d))) { printf("WRONG %s:%d: %s is %g, not %g\\n", __FILE__, __LINE__, #a, left, right); wrong++; } } while (0)
''']
    if sys.argv[1] == '--update': return files(True)
    calls, count = [], 0
    for problem in files(False): out.append(f'static int old{len(out)} = [] {{ printf("WRONG {problem}: run extract.py --update\\n"); return wrong++; }}();')
    for path in sorted(glob.glob(os.path.join(here, '[0-9]*.md'))):
        name = os.path.basename(path)
        lines = open(path).read().split('\n')
        options, before, after, heading, i = '', [], [], '', 0
        while i < len(lines):
            line = lines[i]
            if line.startswith('#'): heading = line.strip('# ')
            if line.startswith('<!-- code'):
                options = line.split(':', 1)[1].replace('-->', '').strip() if ':' in line else ''
                part = before
                while '-->' not in lines[i]:
                    i += 1
                    if lines[i].strip() == '---': part = after
                    elif '-->' not in lines[i]: part.append((i + 1, lines[i]))
            elif line.startswith('```C++'):
                block, i = [], i + 1
                while not lines[i].startswith('```'):
                    block.append((i + 1, lines[i]))
                    i += 1
                count += 1
                o1, i1 = split(before)
                o2, i2 = split(block)
                program = any(l.startswith('int main()') for _, l in o2)
                if program: o2 = [(n, l.replace('int main()', 'int program()').replace('return 0;', 'return;').replace('int program()', 'void program()')) for n, l in o2] # main may end without a return, other functions may not
                text = written(o1 + o2, name)
                body = written(i1 + i2, name) + ('program();\n' if program else '') + written(after, name)
                # windows would stay open: show a few frames, and not on the screen of whoever runs the tests
                shown = lambda s: re.sub(r'(smartWindow window\(\d+, \d+, "[^"]*")\)', r'\1, false)', s.replace('window.isOpen()', '(framesShown++ < 3 && window.isOpen())'))
                frame = 'static int framesShown = 0; (void)framesShown;\n'
                if 'window.isOpen()' in text: text = re.sub(r'(void program\(\)\n(?:#line.*\n)?\{)', lambda m: m.group(1) + (' ' + frame.strip()), shown(text))
                if 'window.isOpen()' in body: body = frame + shown(body)
                throws = re.search(r'throws=(.*)', options)
                if throws:
                    body = '{ bool thrown = false;\ntry {\n' + body + f'}} catch (const std::exception &e) {{ thrown = strstr(e.what(), "{throws.group(1).strip()}") != NULL; if (!thrown) printf("%s\\n", e.what()); }}\nCHECK(thrown); }}\n'
                flags = options.split('throws=')[0].split()
                guard = ' && '.join({'gpu': 'defined(SMART_CUDA)', 'cufft': 'defined(BLACKBOOK_CUFFT)'}[f] for f in flags if f in ('gpu', 'cufft'))
                code = f'namespace block{count} {{\n{text}void run()\n{{\n{body}}}\n}}\n'
                call = f'	test("{name}: {heading}", block{count}::run, {"true" if "window" in flags else "false"}, {2 if "gpus2" in flags else 1});'
                call = call.replace('`', '')
                if guard:
                    code = f'#if {guard}\n{code}#endif\n'
                    call = f'#if {guard}\n{call}\n#endif'
                out.append(code)
                calls.append(call)
                options, before, after = '', [], []
            i += 1
    out.append('''#line 1 "blackbook test"
static int tested = 0, skipped = 0;
static void test(const char *name, void (*run)(), bool window, int gpus)
{
	static int screen = -1; // is there one?
	if (window && screen < 0) { try { smartWindow w(64, 64, "test", false); screen = 1; } catch (const smartError &e) { printf("%s\\n", e.what()); screen = 0; } }
	if ((window && screen == 0) || smartDeviceCount() < gpus) { skipped++; return; }
	const int before = wrong;
	try { run(); smartWait(); }
	catch (const std::exception &e) { printf("WRONG %s: %s\\n", name, e.what()); wrong++; }
	if (wrong != before) printf("      in %s\\n", name);
	tested++;
}
int main()
{
''' + '\n'.join(calls) + '''
	printf("%d blocks of the blackbook tested, %d skipped, %d wrong\\n", tested, skipped, wrong);
	return wrong == 0 ? 0 : 1;
}
''')
    text = '\n'.join(out)
    if not os.path.exists(sys.argv[1]) or open(sys.argv[1]).read() != text:
        open(sys.argv[1], 'w').write(text)

main()
