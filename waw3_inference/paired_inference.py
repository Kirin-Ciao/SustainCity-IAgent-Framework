"""Single-step reproducible wrappers for the legacy MSW entry point.

A uses the unmodified random reset. B changes only reset options and applies
additional validation. Both always use the supplied composition in the optional
action adjustment and neither fits a policy. Use the accompanying evaluator on
the actual national composition to compare their realized IPs.
"""
from __future__ import annotations
import copy,random
import numpy as np
from sustaincity_iagent.predict import _comp_nudge
COMP='food glass metal paper plastic rubber wood yard other'.split()
def seed_stream(seed):
    import torch
    random.seed(int(seed));np.random.seed(int(seed));torch.manual_seed(int(seed))
def validate_inputs(composition,total_mass):
    if set(composition)!=set(COMP):raise ValueError('Supply exactly nine named fractions')
    x=np.asarray([composition[k] for k in COMP],dtype=np.float64)
    if x.shape!=(9,) or not np.isfinite(x).all() or (x<0.).any() or (x>1.).any() or abs(x.sum()-1.)>1.e-6:
        raise ValueError('Require finite nonnegative fractions in [0,1] summing to one, not percentages')
    if not np.isfinite(float(total_mass)) or not 0.<float(total_mass)<=np.finfo('float32').max:
        raise ValueError('Mass must be positive and representable')
    return x
def check_fixed(env,obs,comp,mass):
    x=np.asarray([comp[k] for k in COMP],np.float32); x=x/x.sum()
    if np.shape(obs)!=(39,) or not np.isfinite(obs).all():raise ArithmeticError('Invalid observation')
    for values in [obs[29:38],env.state[29:38],env.composition_vector,[env.composition[k] for k in COMP]]:
        if not np.allclose(values,x,rtol=0,atol=2e-7):raise ArithmeticError('Composition was replaced')
    if float(env.total_mass)!=float(mass) or not all(float(u)==float(np.float32(mass)) for u in [obs[-1],env.state[-1]]):
        raise ArithmeticError('Mass was replaced')
def transition(env,model,composition,total_mass,variant,*,apply_comp_nudge=True):
    if variant not in ('A_random_reset','B_fixed_input'):raise ValueError(variant)
    if variant=='B_fixed_input':validate_inputs(composition,total_mass)
    composition={k:float(composition[k]) for k in COMP}
    total_mass=float(total_mass)
    env.total_mass=total_mass
    env.composition=copy.deepcopy(composition)
    env.composition_vector=np.array([composition[k] for k in COMP],dtype=np.float32)
    if variant=='A_random_reset':
        obs,_=env.reset()
    else:
        obs,_=env.reset(options={'composition':composition,'total_mass':float(total_mass)})
        check_fixed(env,obs,composition,total_mass)
    before=obs.copy()
    mass=float(env.total_mass)
    actual=np.asarray([env.composition[k] for k in COMP],float)
    raw,_=model.predict(obs,deterministic=True)
    action=_comp_nudge(raw,composition) if apply_comp_nudge else raw
    obs,reward,terminated,truncated,info=env.step(action)
    if variant=='B_fixed_input':check_fixed(env,obs,composition,total_mass)
    if not (np.isfinite(raw).all() and np.isfinite(action).all() and np.isfinite(obs).all() and np.isfinite(reward)):raise ArithmeticError('Non-finite policy output')
    return dict(before=before,after=obs.copy(),actual_mass=mass,actual=actual,raw_action=raw.copy(),action=action.copy(),ip=obs[:29].copy(),
                reward=float(reward),terminated=bool(terminated),truncated=bool(truncated),info=copy.deepcopy(info))
def A_random_reset(env,model,composition,total_mass,**kwargs):
    return transition(env,model,composition,total_mass,'A_random_reset',**kwargs)
def B_fixed_input(env,model,composition,total_mass,**kwargs):
    return transition(env,model,composition,total_mass,'B_fixed_input',**kwargs)
