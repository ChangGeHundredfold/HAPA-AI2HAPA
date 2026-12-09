"""Shared literal Algorithm 8.1 Adaptive FSPS-NLS state machine.

Problem callbacks represent g(Ax)+h(x), f(Kx), and the exact closed-form
projection. The carried merit curvature delta_k is distinct from the NLS
trial curvature. The printed delta_{k+1}:=delta_k is the default convention.
"""
from dataclasses import dataclass,asdict,is_dataclass
from collections import deque
import math,time
import numpy as np

IMPLEMENTATION_VERSION='adaptive_fsps_algorithm8_1_literal_20261207_v1'


@dataclass(frozen=True)
class AdaptiveConfig:
    beta: float=1.6
    chi: float=1.1
    q: float=.999
    gamma0: float=1.
    epsilon: float=1e-8
    mu: float=.005
    eta: float=1.15
    c: float=1e-4
    T: int=5
    ell: int=100
    t: int=250
    max_iter: int=500
    time_limit: float=120.
    step_tol: float=1e-6
    stop_rule: str='relative_step'
    window_measure: str='absolute'
    window_q: int=500
    window_tol: float=1e-12
    delta_carry_policy: str='literal'
    delta0: object=None
    x0: object=None
    u0: object=None
    record_iterates: bool=False
    trace_stride: int=1


def resolve_config(config=None):
    raw={} if config is None else (asdict(config) if is_dataclass(config) else dict(config))
    aliases={'line_search_max_trials':'t','gamma_max_trials':'ell','c_ls':'c',
             'time_limit_seconds':'time_limit','time_limit_sec':'time_limit',
             'relative_step_tol':'step_tol','rel_step_tol':'step_tol'}
    for old,new in aliases.items():
        if old in raw:
            if new in raw and raw[new]!=raw[old]:raise ValueError('Conflicting '+old+' and '+new)
            raw[new]=raw.pop(old)
    cfg=AdaptiveConfig(**raw)
    positive=['chi','gamma0','epsilon','mu','eta','c']
    if not all(np.isfinite(getattr(cfg,k)) and getattr(cfg,k)>0 for k in positive):raise ValueError('Positive finite scalar required')
    if not(0<cfg.beta<2 and cfg.chi>1 and 0<cfg.q<1 and cfg.eta>1 and cfg.mu<1):raise ValueError('Invalid Algorithm 8.1 parameter')
    for k in ['ell','t','window_q','trace_stride']:
        v=getattr(cfg,k)
        if int(v)!=v or v<1:raise ValueError(k+' must be a positive integer')
    for k in ['T','max_iter']:
        v=getattr(cfg,k)
        if int(v)!=v or v<0:raise ValueError(k+' must be a nonnegative integer')
    if not(np.isfinite(cfg.time_limit) and cfg.time_limit>=0 and np.isfinite(cfg.step_tol) and cfg.step_tol>=0 and np.isfinite(cfg.window_tol) and cfg.window_tol>=0):raise ValueError('Invalid stopping parameter')
    if cfg.stop_rule not in ['relative_step','objective_window']:raise ValueError('Unknown stopping rule')
    if cfg.window_measure not in ['absolute','relative']:raise ValueError('Unknown objective window measure')
    if cfg.delta_carry_policy not in ['literal','accepted_trial']:raise ValueError('Unknown delta carry policy')
    if cfg.delta0 is not None and not(np.isfinite(cfg.delta0) and cfg.delta0>0):raise ValueError('delta0 must be positive')
    return cfg


def run(model,config=None,*,start_time=None):
    """Run the common loop; model construction can be timed via start_time.

    model: x0,L_h,sigma_A_squared, objective(x),state(x,gamma)->(z,psi_base),
    smooth_grad(x),denominator(x),denominator_subgrad(x),projection(v),adjoint(z).
    psi_base=<Ax,z>-g*(z)+h(x)-gamma/2||z||²; no delta term in callback.
    """
    started=time.perf_counter() if start_time is None else start_time
    cfg=resolve_config(config)
    x=np.asarray(model.x0 if cfg.x0 is None else cfg.x0,dtype=float).copy()
    u=x.copy() if cfg.u0 is None else np.asarray(cfg.u0,dtype=float).copy()
    if x.ndim!=1 or u.shape!=x.shape or not(np.all(np.isfinite(x)) and np.all(np.isfinite(u))):raise ValueError('Invalid starting vectors')
    L=float(model.L_h);sig2=float(model.sigma_A_squared)
    if not(np.isfinite(L+sig2) and L>=0 and sig2>=0):raise ValueError('Invalid problem constants')
    gamma=float(cfg.gamma0)
    delta=float(cfg.delta0) if cfg.delta0 is not None else cfg.chi*(L+2*sig2/gamma)
    if delta<=0 or not np.isfinite(delta):raise ValueError('Invalid initial curvature')
    counts=dict(objective_evaluations=0,state_evaluations=0,gamma_positivity_trials=0,
        positivity_shrinks=0,norm_gamma_shrinks=0,line_search_trials=0,backtracks=0,
        simplex_projections=0,projections=0,accepted_steps=0,oracle_calls=0,inner_iterations=0)
    rows=[];last_row=None;changes=deque(maxlen=cfg.window_q);status='max_iter';detail=None
    initial_theta=None;initial_delta=delta
    initial_objective=float(model.objective(x));counts['objective_evaluations']+=1
    if not np.isfinite(initial_objective):raise ValueError('Initial objective is not finite')
    values=[initial_objective]
    setup_seconds=time.perf_counter()-started
    def expired():return time.perf_counter()-started>=cfg.time_limit
    def finish():
        if last_row is not None and (not rows or rows[-1]['iteration']!=last_row['iteration']):
            rows.append(last_row)
        seconds=time.perf_counter()-started
        parameters={k:v for k,v in asdict(cfg).items() if k not in ['x0','u0']}
        parameters.update(L_h=L,sigma_A_squared=sig2,initial_delta=initial_delta,
            initialization_u='x0' if cfg.u0 is None else 'provided',
            relative_step_denominator='max(machine_epsilon,norm(x_k))',
            objective_window_change=('abs(F(x_next)-F(x_current))' if cfg.window_measure=='absolute' else
                'abs(F(x_next)-F(x_current))/max(1,abs(F(x_current)))'),
            loop_budget_convention='at most max_iter accepted outer updates',
            trace_retention='first accepted step, every trace_stride step, last accepted step; counters and stopping updated every step',
            update_order='refresh_z_theta_at_x -> project_from_u_NLS -> relaxed_u -> gamma_test',
            implementation_version=IMPLEMENTATION_VERSION)
        if hasattr(model,'stats'):counts.update(model.stats())
        result=dict(method='adaptive_fsps_nls',implementation_version=IMPLEMENTATION_VERSION,
            x=x.copy(),u=u.copy(),gamma=gamma,delta=delta,seconds=seconds,status=status,
            iterations=counts['accepted_steps'],history=rows,parameters=parameters,counts=counts,
            initial_objective=initial_objective,initial_theta=initial_theta,setup_seconds=setup_seconds)
        if detail is not None:result['failure_detail']=detail
        return result
    if expired():status='time_limit';return finish()
    for k in range(cfg.max_iter):
        if expired():status='time_limit';break
        prev=x.copy();old_u=u.copy();old_gamma=gamma;old_delta=delta
        denominator=float(model.denominator(x))
        if not np.isfinite(denominator) or denominator<=0:status='nonpositive_denominator';break
        distance2=float(np.sum((x-u)**2));positivity=[];positive=False
        for j in range(cfg.ell):
            if expired():status='time_limit';break
            trial_gamma=old_gamma*(cfg.q**j)
            if not np.isfinite(trial_gamma) or trial_gamma<=0:
                status='nonfinite_gamma';detail='Positivity smoothing parameter underflowed';break
            z,base=model.state(x,trial_gamma)
            z=np.asarray(z,dtype=float);base=float(base)
            counts['state_evaluations']+=1;counts['gamma_positivity_trials']+=1
            psi=base+.5*old_delta*distance2
            theta=psi/denominator
            positivity.append(dict(trial=j,gamma=trial_gamma,psi=psi,theta=theta))
            if np.isfinite(theta) and theta>0:
                gamma=trial_gamma;positive=True;counts['positivity_shrinks']+=j;break
        if not positive:
            if status not in ['time_limit','nonfinite_gamma']:status='positivity_failed';detail='No positive merit within ell trials'
            break
        if initial_theta is None:initial_theta=float(theta)
        if not np.all(np.isfinite(z)):status='nonfinite_state';break
        base_delta=cfg.chi*(L+2*sig2/gamma)
        direction=theta*np.asarray(model.denominator_subgrad(x))-np.asarray(model.smooth_grad(x))-np.asarray(model.adjoint(z))
        if direction.shape!=x.shape or not np.all(np.isfinite(direction)):status='nonfinite_direction';break
        reference=max(values[-(cfg.T+1):]);accepted=False
        for bt in range(cfg.t):
            if expired():status='time_limit';break
            trial_delta=cfg.mu*(cfg.eta**bt)*base_delta
            if not np.isfinite(trial_delta) or trial_delta<=0:status='nonfinite_curvature';break
            candidate=np.asarray(model.projection(u+direction/trial_delta),dtype=float)
            counts['projections']+=1;counts['simplex_projections']+=int(getattr(model,'projection_kind','')=='simplex')
            counts['line_search_trials']+=1
            if not np.all(np.isfinite(candidate)):counts['backtracks']+=1;continue
            objective=float(model.objective(candidate));counts['objective_evaluations']+=1
            step2=float(np.sum((candidate-x)**2));rhs=reference-.5*cfg.c*step2
            if np.isfinite(objective) and objective<=rhs:accepted=True;break
            counts['backtracks']+=1
        if not accepted:
            if status not in ['time_limit','nonfinite_curvature']:status='line_search_failed';detail='NLS exhausted t trials'
            break
        u_next=u-cfg.beta*(u-candidate)
        z_norm=float(np.linalg.norm(z))
        norm_threshold=min(cfg.epsilon/gamma,math.sqrt(2*cfg.epsilon/gamma))
        norm_shrink=z_norm>norm_threshold
        gamma_next=gamma*cfg.q if norm_shrink else gamma
        delta_next=(cfg.chi*(L+2*sig2/gamma_next) if norm_shrink else
                    (old_delta if cfg.delta_carry_policy=='literal' else trial_delta))
        if not np.isfinite(gamma_next+delta_next) or gamma_next<=0:status='nonfinite_state';break
        if expired():status='time_limit';break
        relative=float(np.linalg.norm(candidate-prev)/max(np.finfo(float).eps,float(np.linalg.norm(prev))))
        change=abs(objective-values[-1])
        if cfg.window_measure=='relative':change/=max(1.,abs(values[-1]))
        x=candidate;u=u_next;gamma=gamma_next;delta=delta_next
        counts['accepted_steps']+=1;counts['norm_gamma_shrinks']+=int(norm_shrink)
        values.append(objective);changes.append(change)
        row=dict(iteration=k+1,objective=objective,original_objective=objective,
            relative_step=relative,step_norm_squared=step2,elapsed=time.perf_counter()-started,
            gamma_before=old_gamma,gamma_used=trial_gamma,gamma_next=gamma_next,
            delta_stored=old_delta,delta_base=base_delta,delta_trial=trial_delta,delta_next=delta_next,
            psi_base=base,psi=psi,theta=float(theta),denominator=denominator,
            norm_x_minus_u_squared=distance2,z_norm=z_norm,norm_threshold=norm_threshold,norm_gamma_shrink=norm_shrink,
            positivity_trials=positivity,line_search_trials=bt+1,line_search_reference=reference,line_search_rhs=rhs,
            u_before_norm=float(np.linalg.norm(old_u)),u_after_norm=float(np.linalg.norm(u)),
            selected_branch=getattr(model,'selected_branch',None),objective_change=change)
        if cfg.record_iterates:row.update(x_before=prev.copy(),u_before=old_u.copy(),x=x.copy(),u=u.copy(),z=z.copy())
        last_row=row
        if k==0 or (k+1)%cfg.trace_stride==0:rows.append(row)
        if cfg.stop_rule=='relative_step' and relative<cfg.step_tol:status='relative_step';break
        if cfg.stop_rule=='objective_window' and len(changes)==cfg.window_q and sum(changes)/cfg.window_q<=cfg.window_tol:
            status='objective_window';break
    return finish()
