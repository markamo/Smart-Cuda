#!/usr/bin/env python3
"""Makes Smart-CUDA-Blackbook.pdf from the pages. Needs pandoc and XeLaTeX (texlive-xetex)."""
import glob, os, re, subprocess, tempfile

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
WEB = 'https://github.com/markamo/Smart-Cuda/blob/v0.3/'
pages = sorted(glob.glob('[0-9]*.md'))
title = {p: open(p).readline().strip('# \n') for p in pages}
slug = lambda text: re.sub(r'[^\w\- ]', '', text.lower()).replace(' ', '-')

def chapter(path):
    out, code, text = [], False, re.sub(r'<!--.*?-->\n?', '', open(path).read(), flags=re.S)
    for number, line in enumerate(text.split('\n')):
        if line.startswith('```'):
            code = not code
            line = line.replace('```C++', '```cpp')
        elif not code:
            m = re.match(r'(#+) (.*)', line)
            if m: # names of headings are only unique within a chapter
                name = path if number == 0 else path + '-' + slug(m.group(2))
                line = f'{m.group(1)} {re.sub(r"^[0-9]+[.] ", "", m.group(2)) if number == 0 else m.group(2)} {{#{slug(name)}}}'
            def link(m):
                text, to = m.groups()
                if to.startswith('http'): return m.group(0)
                file, _, part = to.partition('#')
                if file == '' or file in pages:
                    return f'[{text}](#{slug((file or path) + ("-" + part if part else ""))})'
                return f'[{text}]({WEB}{os.path.normpath(os.path.join("blackbook", file))}{"#" + part if part else ""})'
            line = re.sub(r'(?<!!)\[([^\]]+)\]\(([^)]+)\)', link, line)
        else: line = line.replace('\t', '    ')
        out.append(line)
    return '\n'.join(out)

head = r'''
\usepackage{tikz,fancyhdr,titlesec,fvextra,etoolbox}
\setmainfont{DejaVu Serif}[Scale=0.86]
\setsansfont{DejaVu Sans}[Scale=0.86]
\setmonofont{DejaVu Sans Mono}[Scale=0.76]
\definecolor{fire}{HTML}{C2410C}
\definecolor{shadecolor}{HTML}{F5F4F1}
\RecustomVerbatimEnvironment{Highlighting}{Verbatim}{breaklines,breakanywhere,commandchars=\\\{\},fontsize=\small}
\fvset{breaklines,breakanywhere}
\titleformat{\chapter}[display]{\sffamily\bfseries}{\color{fire}\Huge\thechapter}{0.6em}{\Huge}
\titleformat*{\section}{\sffamily\bfseries\Large}
\titleformat*{\subsection}{\sffamily\bfseries\large\color{fire}}
\setcounter{secnumdepth}{0}
\pagestyle{fancy}\fancyhf{}\fancyfoot[C]{\sffamily\small\thepage}\fancyhead[L]{\sffamily\small\nouppercase{\leftmark}}
\renewcommand{\headrulewidth}{0pt}
\setlength{\headheight}{14pt}
\setlength{\emergencystretch}{3em}
\AtBeginEnvironment{longtable}{\small\raggedright}
\renewcommand{\arraystretch}{1.25}
\def\maxwidth{\linewidth}
\let\oldtexttt\texttt
\renewcommand{\texttt}[1]{{\ttfamily\hyphenchar\font=-1\relax #1}}
'''
cover = r'''
\begin{titlepage}
\begin{tikzpicture}[remember picture,overlay]
\fill[black] (current page.south west) rectangle (current page.north east);
\node[anchor=north,inner sep=0] at ([yshift=-13.2cm]current page.north) {\includegraphics[width=\paperwidth]{../docs/compare.png}};
\node[anchor=north west,text=white,font=\sffamily\bfseries\fontsize{46}{52}\selectfont,align=left] at ([xshift=2cm,yshift=-3.2cm]current page.north west) {Smart CUDA\\Blackbook};
\node[anchor=north west,text=white!75!black,font=\sffamily\Large,align=left,text width=15cm] at ([xshift=2.05cm,yshift=-8.2cm]current page.north west) {Cheat sheet, recipes and reference. And the same programs in plain CUDA, Thrust and Smart CUDA.};
\node[anchor=south west,text=white!75!black,font=\sffamily\large] at ([xshift=2.05cm,yshift=2cm]current page.south west) {Mark Amo-Boateng \quad Version 0.3, in development};
\end{tikzpicture}
\end{titlepage}
'''
with tempfile.TemporaryDirectory() as folder:
    w = lambda name, text: open(os.path.join(folder, name), 'w').write(text) and os.path.join(folder, name)
    book = w('book.md', '\n\n'.join(chapter(p) for p in pages))
    subprocess.run(['pandoc', book, '-f', 'markdown-implicit_figures-tex_math_dollars+pipe_tables+lists_without_preceding_blankline', '-o', 'Smart-CUDA-Blackbook.pdf', '--pdf-engine=xelatex', '--toc', '--toc-depth=3',
        '--top-level-division=chapter', '--syntax-highlighting=tango', '-H', w('head.tex', head), '-B', w('cover.tex', cover), '--columns=90',
        '-V', 'documentclass=report', '-V', 'papersize=a4', '-V', 'geometry:margin=2.1cm', '-V', 'colorlinks=true', '-V', 'linkcolor=fire', '-V', 'urlcolor=fire', '-V', 'toccolor=black',
        '-M', 'title-meta=Smart CUDA Blackbook', '-M', 'author-meta=Mark Amo-Boateng', '--resource-path=.:..'], check=True)
print('Smart-CUDA-Blackbook.pdf')
