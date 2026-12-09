"""Generate shared inputs, run the paper experiments, and write Tables 1--4."""
from pathlib import Path
import argparse
import csv
import importlib.metadata
import json
import os
import statistics
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def preflight(needs_mosek):
    if sys.version_info<(3,10):
        raise RuntimeError('Python 3.10 or later is required; the paper used 3.10.12.')
    packages={}
    for name in ('numpy','scipy','pandas','numba','mpmath','threadpoolctl'):
        try:
            packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as error:
            raise RuntimeError('Install dependencies first: python -m pip install -r requirements.txt') from error
    if needs_mosek:
        try:
            import mosek
            with mosek.Env() as env,env.Task(0,0) as task:
                task.putintparam(mosek.iparam.num_threads,1)
                task.appendvars(1)
                task.putvarbound(0,mosek.boundkey.lo,1.0,0.0)
                task.putcj(0,1.0)
                task.putobjsense(mosek.objsense.minimize)
                task.optimize()
            packages['Mosek']=importlib.metadata.version('Mosek')
        except Exception as error:
            raise RuntimeError('Sharpe DPA uses MOSEK and requires a valid license. Configure your MOSEK license, then rerun. '
                'To check the other methods only, add --skip-sharpe-dpa (this omits one Table 3 method).\n'+str(error)) from error
    return packages


def jobs(config,tables,quick,skip_dpa,output,data_root):
    from data_inputs import source_matrices,sparse_input,sharpe_input
    sparse=config['sparse'];sharpe=config['sharpe']
    raw=None
    if any(table in (1,2) for table in tables):
        raw=source_matrices(sparse,output/'inputs/source_matrices',data_root)
    for table in tables:
        if table in (1,2):
            datasets=['TDT2'] if quick else list(sparse['datasets'])
            sizes=[sparse['sizes'][0]] if quick else sparse['sizes']
            seeds=sparse['seeds'][:1] if quick else sparse['seeds']
            for dataset in datasets:
                for m,n in sizes:
                    for seed in seeds:
                        path=sparse_input(sparse,dataset,m,n,seed,output/'inputs/sparse',raw)
                        case={'dataset':dataset,'m':m,'n':n}
                        for method in sparse['tables'][str(table)]:
                            # Table 2 uses the identical Table 1 AI2HAPA runs.
                            identity=f'sparse/{dataset}_m{m}_n{n}_s{seed}__{method}'
                            yield table,identity,dict(family='sparse',case=case,seed=seed,quick=quick,input=str(path),
                                method=method,parameters=sparse['methods'][method])
        else:
            sizes=sharpe['sizes'][:1] if quick else sharpe['sizes']
            seeds=sharpe['seeds'][:1] if quick else sharpe['seeds']
            for size_index,(n,m1,m2) in enumerate(sizes):
                for seed in seeds:
                    path=sharpe_input(n,m1,m2,seed,output/'inputs/sharpe')
                    for group in sharpe['tables'][str(table)]['groups']:
                        methods=[m for m in group['methods'] if not(skip_dpa and m['method']=='dpa')]
                        if not methods:
                            continue
                        order=group['order']
                        shift=(size_index+seed)%len(order)
                        rotated=order[shift:]+order[:shift]
                        methods=sorted(methods,key=lambda m:rotated.index(m['original_method']))
                        identity=f'sharpe/table{table}_n{n}_m1_{m1}_m2_{m2}_s{seed}__{group["backend"]}'
                        yield table,identity,dict(family='sharpe',case={'n':n,'m1':m1,'m2':m2},seed=seed,quick=quick,
                            input=str(path),backend=group['backend'],methods=methods,
                            residual_absolute_error=sharpe['residual_absolute_error'])


def summarize(rows,output,quick,skip_dpa,tables):
    names={'dpa':'DPA','pgsa_be':'PGSA-BE','enhanced_epsa':'Enhanced e-PSA','pcd':'PCD',
           'hapa':'HAPA','ai2hapa':'AI2HAPA','adaptive':'Adaptive FSPS-NLS',
           'no_inertia':'Without inertia','fixed_gap':'Fixed inner accuracy'}
    folder=output/'tables';folder.mkdir(exist_ok=True)
    summaries=[]
    for table in tables:
        selected=[row for row in rows if row['table']==table]
        # Ensure that a missing or duplicate trial cannot silently change a mean.
        identities=set()
        groups={}
        for row in selected:
            case=json.dumps(row['case'],sort_keys=True)
            identity=(case,row['method'],row['seed'])
            if identity in identities:
                raise RuntimeError('Duplicate result: '+str(identity))
            identities.add(identity)
            groups.setdefault((case,row['method']),[]).append(row)
        expected_seeds={100} if quick and table<3 else {0} if quick else set(range(100,105)) if table<3 else set(range(50))
        means=[]
        for (case,method),values in sorted(groups.items()):
            if {v['seed'] for v in values}!=expected_seeds:
                raise RuntimeError('Missing trial(s) for table '+str(table)+': '+case+' '+method)
            means.append(dict(table=table,**json.loads(case),method=names[method],instances=len(values),
                objective=statistics.fmean(v['objective'] for v in values),
                proximal_residual=statistics.fmean(v['residual'] for v in values),
                seconds=statistics.fmean(v['seconds'] for v in values)))
        expected_groups=({1:7,2:2,3:5 if skip_dpa else 6,4:3} if quick else
                         {1:112,2:32,3:30 if skip_dpa else 36,4:18})[table]
        if len(means)!=expected_groups:
            raise RuntimeError(f'Table {table}: expected {expected_groups} configuration/method groups, found {len(means)}')
        fields=['table','dataset','m','n','method','instances','objective','proximal_residual','seconds'] if table<3 else ['table','n','m1','m2','method','instances','objective','proximal_residual','seconds']
        with (folder/f'table_{table}.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(means)
        with (folder/f'table_{table}.md').open('w',encoding='utf-8') as stream:
            stream.write('| '+' | '.join(fields)+' |\n| '+' | '.join(['---']*len(fields))+' |\n')
            for row in means:
                values=[format(row[key],'.9g') if isinstance(row[key],float) else str(row[key]) for key in fields]
                stream.write('| '+' | '.join(values)+' |\n')
        summaries.append({'table':table,'method_configuration_groups':len(means),'instance_results':len(selected)})
    write(folder/'summary.json',dict(quick_check=quick,sharpe_dpa_omitted=skip_dpa,tables=summaries,
          note='Fresh measured results. Quick checks change time budgets and use one instance; they do not reproduce the full paper tables.'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables',type=int,nargs='+',choices=(1,2,3,4),default=[1,2,3,4])
    parser.add_argument('--quick',action='store_true',help='One instance per family with short time budgets; pipeline check only')
    parser.add_argument('--skip-sharpe-dpa',action='store_true',help='Omit only the licensed DPA method from Table 3')
    parser.add_argument('--data-root',type=Path,help='Optional local directory containing the four original source MAT files')
    parser.add_argument('--output',type=Path,help='Output/checkpoint directory; completed runs are reused on restart')
    parser.add_argument('--check',action='store_true',help='Check installed dependencies and required MOSEK license, then exit')
    args=parser.parse_args()
    tables=sorted(set(args.tables))
    config=read(ROOT/'experiment_settings.json')
    packages=preflight(3 in tables and not args.skip_sharpe_dpa)
    print('Dependency checks passed.',flush=True)
    if args.check:
        return
    output=(args.output or ROOT/('quick_results' if args.quick else 'results')).resolve()
    output.mkdir(parents=True,exist_ok=True)
    settings_file=output/'settings_used.json'
    settings={'quick':args.quick,'settings':config}
    if settings_file.exists() and read(settings_file)!=settings:
        raise RuntimeError('This output directory uses different settings. Choose a new --output directory.')
    write(settings_file,settings)
    write(output/'environment.json',dict(python=sys.version,platform=sys.platform,packages=packages))
    rows=[];count=0
    for table,identity,task in jobs(config,tables,args.quick,args.skip_sharpe_dpa,output,args.data_root):
        result=output/'runs'/(identity+'.json')
        task['output']=str(result);task['failure_record']=str(result.with_suffix('.failure.json'))
        if result.is_file():
            answer=read(result)
            if answer['quick']!=args.quick or answer['case']!=task['case'] or answer['seed']!=task['seed']:
                raise RuntimeError('Inconsistent checkpoint: '+str(result))
        else:
            task_path=output/'current_task.json';write(task_path,task)
            log=output/'logs'/(identity+'.log');log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('w',encoding='utf-8') as stream:
                process=subprocess.run([sys.executable,'-B',str(ROOT/'experiment_worker.py'),str(task_path)],
                    stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT)
            if process.returncode:
                print(log.read_text(encoding='utf-8',errors='replace'),file=sys.stderr)
                raise RuntimeError('Experiment failed; see '+str(log))
            answer=read(result)
        if answer['family']!=task['family']:
            raise RuntimeError('Checkpoint family differs: '+str(result))
        expected={task['method']} if task['family']=='sparse' else {m['method'] for m in task['methods']}
        if {r['method'] for r in answer['records']}!=expected:
            raise RuntimeError('Checkpoint method selection differs: '+str(result))
        for record in answer['records']:
            rows.append(dict(table=table,case=task['case'],seed=task['seed'],**record))
        count+=1
        print(f'[{count}] Table {table}: {identity}',flush=True)
    summarize(rows,output,args.quick,args.skip_sharpe_dpa,tables)
    print('Finished. Tables: '+str(output/'tables'),flush=True)


if __name__=='__main__':
    try:
        main()
    except (RuntimeError,FileNotFoundError) as error:
        print(str(error),file=sys.stderr)
        sys.exit(1)
