"""Isolated method execution; all residual evaluation follows the method timer."""
from pathlib import Path
import argparse
import importlib
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parent
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True


def ready(value):
    if hasattr(value, 'tolist'):
        return ready(value.tolist())
    if isinstance(value, dict):
        return {str(key): ready(item) for key, item in value.items() if not callable(item)}
    if isinstance(value, (list, tuple)):
        return [ready(item) for item in value]
    if isinstance(value, float) and not __import__('math').isfinite(value):
        return None
    return value


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(ready(value), indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)


def bind_cpu():
    if hasattr(os, 'sched_getaffinity') and hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    elif os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        api = ctypes.WinDLL('kernel32', use_last_error=True)
        api.GetCurrentProcess.restype = wintypes.HANDLE
        api.GetProcessAffinityMask.argtypes = [wintypes.HANDLE,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
        api.SetProcessAffinityMask.argtypes = [wintypes.HANDLE,ctypes.c_size_t]
        process = api.GetCurrentProcess(); allowed=ctypes.c_size_t(); system=ctypes.c_size_t()
        if not api.GetProcessAffinityMask(process,ctypes.byref(allowed),ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not api.SetProcessAffinityMask(process,allowed.value & -allowed.value):
            raise ctypes.WinError(ctypes.get_last_error())


def sparse(task):
    import numpy as np
    from sparse_recovery.data import load_instance_npz
    instance = load_instance_npz(Path(task['input']))
    with np.load(task['input'], allow_pickle=False) as saved:
        x0 = saved['x0'].copy(); lf = float(saved['L_f'])
    method = task['method']
    p = {key: {'Lf':lf,'2*Lf':2*lf,'1/Lf':1/lf}.get(value,value) if isinstance(value,str) else value
         for key,value in task['parameters'].items()}
    if task['quick']:
        p['time_limit' if method=='adaptive' else 'time_limit_sec'] = 0.2
    if method == 'adaptive':
        from sparse_recovery.algorithms.adaptive_fsps.sparse_adapter import run_adaptive_sparse
        from sparse_recovery.sparse_metric_mp import evaluate_sparse_mp80
        answer = run_adaptive_sparse(instance, x0.copy(), p, known_lipschitz=lf)
        x = np.asarray(answer['x'],dtype=float)
        seconds = answer['seconds']; status=answer['status']; iterations=answer.get('iterations')
        evaluation = evaluate_sparse_mp80(instance, x, lf)
        residual = evaluation['R_Lf']
    else:
        name = {'ai2hapa':'aii_hapa','no_inertia':'aii_hapa','pcd':'pcd_new'}.get(method,method)
        module = importlib.import_module('sparse_recovery.algorithms.'+name)
        for path in ('sparse_recovery.common','sparse_recovery.algorithms.hfdca_common',module.__name__):
            target = importlib.import_module(path)
            if hasattr(target,'spectral_norm_squared'):
                target.spectral_norm_squared = lambda _matrix: lf
        presentation = 0.0
        original = module.finalize_result
        def timed_finalize(*args,**kwargs):
            nonlocal presentation
            begin=time.perf_counter()
            try:
                return original(*args,**kwargs)
            finally:
                presentation += time.perf_counter()-begin
        module.finalize_result=timed_finalize
        begin=time.perf_counter()
        p['absolute_deadline']=begin+p['time_limit_sec']
        try:
            answer=module.run_algorithm(instance,params=p,x0=x0,seed=task['seed'])
        finally:
            module.finalize_result=original
        seconds=max(0.0,time.perf_counter()-begin-presentation)
        x=answer.x_final;status=answer.stop_reason;iterations=answer.n_iter
        from sparse_residual import stable_residual
        residual=stable_residual(instance,x,lf)
    from sparse_recovery.model import numerator_phi,denominator_g
    objective=numerator_phi(x,instance.G,instance.y,instance.gamma)/denominator_g(x,instance.gamma,instance.k)
    p.pop('absolute_deadline',None)
    return dict(method=method,objective=float(objective),residual=float(residual),seconds=float(seconds),
                status=status,iterations=iterations,x=x,parameters=p,tau_evaluation=lf)


def sharpe(task):
    import numpy as np
    backend=task['backend']
    common=ROOT/'sharpe/common'
    sys.path[:0]=[str(ROOT/'sharpe'/backend),str(common),str(ROOT/'sharpe')]
    if backend=='hybrid':
        sys.path.remove(str(ROOT/'sharpe'/backend))
    if backend=='adaptive':
        # The original Adaptive endpoint evaluator uses this dual implementation.
        sys.path.insert(1,str(ROOT/'sharpe/dpa'))
    with np.load(task['input'],allow_pickle=False) as saved:
        A,r,C,x0=(saved[name].copy() for name in ('A','r','C','x0'))
    if backend=='hybrid':
        algorithm=importlib.import_module('hybrid.algorithms')
        importlib.import_module('hybrid.pure_dual').prepare()
        importlib.import_module('pure_dual').prepare()
    elif backend=='adaptive':
        algorithm=importlib.import_module('sharpe_adapter')
    else:
        algorithm=importlib.import_module('algorithms')
        importlib.import_module('pure_dual').prepare()
    evaluate=importlib.import_module('evaluation').evaluate_endpoint
    returned=[]
    for item in task['methods']:
        p={**item['config'],'x0':x0.copy()}
        if task['quick']:
            p['time_limit']=2.0
        answer=(algorithm.run_adaptive_sharpe(A,r,C,p) if backend=='adaptive' else
                algorithm.run_method(item['algorithm'],A,r,C,p))
        if answer['status']=='inner_failed':
            write(task['failure_record'],dict(method=item['method'],run=answer))
            raise RuntimeError('Inner solver failed; see '+task['failure_record'])
        returned.append((item,p,answer))
    records=[]
    for item,p,answer in returned:
        x=np.asarray(answer['x'],dtype=float)
        evaluation=evaluate(x,A,r,C,target=task['residual_absolute_error'])
        objective=float(np.max(r-A@x)/np.max(np.einsum('mij,j->mi',C,x,optimize=False)@x))
        p.pop('x0')
        records.append(dict(method=item['method'],objective=objective,residual=float(evaluation['R1']),
            seconds=float(answer['seconds']),status=answer['status'],iterations=answer.get('iterations'),
            x=x,parameters=p,tau_evaluation=1.0,evaluation=evaluation))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',type=Path)
    args=parser.parse_args()
    task=json.loads(args.task.read_text(encoding='utf-8'))
    os.environ['NUMBA_CACHE_DIR']=str(Path(task['output']).parent/'numba_cache')
    bind_cpu()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        records=[sparse(task)] if task['family']=='sparse' else sharpe(task)
    write(task['output'],dict(family=task['family'],case=task['case'],seed=task['seed'],
                             quick=task['quick'],records=records))


if __name__=='__main__':
    main()
