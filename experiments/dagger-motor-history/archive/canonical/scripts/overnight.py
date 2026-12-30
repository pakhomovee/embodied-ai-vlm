"""Continuous round-9 fork. Stop via the run-specific STOP file or SIGTERM."""
import fcntl, os, subprocess, signal, time
from scripts.common import FORK, CODE, ROOT, RUN, block, read, write, ckpt, guard, now, log
from scripts.results import checked,render
from scripts.protocol import BASE
PYTHON=os.environ['D1_PY']
STOP=ROOT/'STOP'
END=None
stopping=False

def stop(signum,frame):
    global stopping
    stopping=True

def expired():
    return stopping or STOP.exists()

def state(r,stage,**extra):
    write(ROOT/'status.json',dict(run=RUN,pid=os.getpid(),round=r,stage=stage,when=now(),end_utc=END,**extra))
    render()

def batch(*jobs):
    """Only overlap evaluation with collection from that same frozen actor."""
    running={}
    def update():
        r=next(iter(running))[0]
        name=' + '.join(f'{n} R{i}' for i,n in running)
        state(r,name,children=[p.pid for p,_,_ in running.values()])
    try:
        for r,name,argv in jobs:
            if expired():raise SystemExit(75)
            guard()
            logfile=ROOT/'logs'/f'{name}-{r:04d}.log'
            log('START',r,name,'log',logfile)
            with logfile.open('a',buffering=1) as f:
                print(now(),*argv,file=f)
                p=subprocess.Popen(argv,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,cwd=CODE)
            running[r,name]=(p,time.monotonic(),logfile)
        update()
        while running:
            if expired():raise SystemExit(75)
            for key,(p,tic,logfile) in list(running.items()):
                if p.poll() is None:continue
                r,name=key
                if p.returncode==75:raise SystemExit(75)
                if p.returncode:raise RuntimeError(f'{name} returned {p.returncode}, see {logfile}')
                del running[key]
                log('DONE',r,name,round(time.monotonic()-tic,1),'s')
                if name=='eval':
                    log('VERIFIED',r,check(r)['by_task'])
                if running:update()
            if running:time.sleep(.5)
    finally:
        for p,_,_ in running.values():
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        deadline=time.monotonic()+4
        for p,_,_ in running.values():
            try:p.wait(timeout=max(0,deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                p.wait()

def check(r):
    score,_=checked(r,verify_file=True)
    return score

def job(r,name):
    return r,name,[PYTHON,'-u','-m','scripts.'+name,str(r)]

def collected(r):
    return all((block(r,b)/'manifest.json').is_file() for b in range(5))

def main():
    guard()
    lock=(CODE/'.run.lock').open('a')
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    r=FORK
    try:
        from scripts.provenance import snapshot
        snapshot()
        assert ckpt(r).is_file()
        while True:
            if expired():raise SystemExit(75)
            guard()
            if not ckpt(r).exists():
                if not collected(r):
                    batch(job(r,'collect'))
                assert collected(r)
                if not (ROOT/'reports'/f'domains-{r:04d}.json').exists():
                    batch(job(r,'domains'))
                batch(job(r,'train'))
            if not (BASE/'reports'/f'eval-physical-{r:04d}.json').exists():
                jobs=[(r,'eval',[str(CODE/'evaluate.sh'),str(r)])]
                if r>FORK and not expired() and not collected(r+1) and not (ROOT/'serial').exists():
                    jobs.append(job(r+1,'collect'))
                batch(*jobs)
            report=check(r)
            if r>FORK and not (BASE/'reports'/f'physical-coverage-{r:04d}.json').is_file():
                batch(job(r,'coverage_physical'))
            state(r,'verified',completed=r)
            r+=1
    except SystemExit:
        state(r,'stopped')
        log('STOPPED',r)
        return
    except BaseException as exc:
        state(r,'error',error=str(exc))
        raise

if __name__=='__main__':main()
