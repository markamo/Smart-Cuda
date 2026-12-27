# check.py DIR [tasks...]: compiles and runs t01.cu to t10.cu in DIR, prints the score, and writes DIR/feedback.txt for the agent
import subprocess,sys,os,json
T=os.path.dirname(os.path.abspath(__file__)); I=os.path.join(T,'..','..','smartCudaTest','smartCudaTest')
subprocess.run(['g++','-O2','-o',T+'/reference',T+'/reference.cpp'],check=True)
subprocess.run(['gcc','-shared','-fPIC','-w','-o',T+'/leakcheck.so',T+'/leakcheck.c','-ldl'],check=True)
d=os.path.abspath(sys.argv[1]); tasks=sys.argv[2:] or ['t%02d'%i for i in range(1,11)]; res={}; fb=[]
def close(a,b):
    a,b=a.split('\n'),b.split('\n')
    if len(a)!=len(b): return False
    for x,y in zip(a,b):
        if x.strip()==y: continue
        try:
            if '.' not in y or abs(float(x)-float(y))>0.002: return False
        except ValueError: return False
    return True
for t in tasks:
    src=f'{d}/{t}.cu'; exe=f'{d}/{t}.exe'; r='ok'; msg=''
    if os.path.exists(exe): os.remove(exe)
    if not os.path.exists(src): r='missing'; msg='file missing'
    else:
        c=subprocess.run([os.environ.get('NVCC','nvcc'),'-std=c++17','-O2','-w','-cudart=shared','-I',I,'-o',exe,src],capture_output=True,text=True)
        if c.returncode: r='compile'; msg=(c.stderr+c.stdout)[:2500]
        else:
            lo=f'{d}/{t}.leak'
            if os.path.exists(lo): os.remove(lo)
            try:
                p=subprocess.run([exe],capture_output=True,text=True,timeout=60,env=dict(os.environ,LD_PRELOAD=T+'/leakcheck.so',LEAK_OUT=lo))
                want=subprocess.run([T+'/reference',str(int(t[1:]))],capture_output=True,text=True).stdout.strip()
                if p.returncode: r='crash'; msg=f'exit code {p.returncode}\nstdout:\n{p.stdout[:800]}\nstderr:\n{p.stderr[:1500]}'
                elif not close(p.stdout.strip(),want): r='wrong'; msg=f'wrong output. It printed:\n{p.stdout[:800]}\nstderr:\n{p.stderr[:1500]}'
                else:
                    live,bad=map(int,open(lo).read().split())
                    if live>0 or bad>0: r='leak'; msg=f'the output is right, but {live} CUDA allocations were never freed and {bad} frees failed'
            except subprocess.TimeoutExpired: r='timeout'; msg='did not finish in 60 seconds'
    res[t]=r
    if r!='ok': fb.append(f'== {t}: {msg}')
open(d+'/feedback.txt','w').write('\n'.join(fb))
lines=sum(len([l for l in open(f'{d}/t{i:02d}.cu') if l.strip() and not l.strip().startswith('//')]) for i in range(1,11) if os.path.exists(f'{d}/t{i:02d}.cu'))
print(os.path.basename(d),sum(v=='ok' for v in res.values()),'/',len(res),{k:v for k,v in res.items() if v!='ok'},'lines',lines)
