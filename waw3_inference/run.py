"""Frozen-policy A and B runners. Execute as python -m waw3_inference.run from the repository root."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from sustaincity_iagent import predict
from .paired_inference import COMP,seed_stream,transition
from .static_evaluator import IPS,MET,ROUTES,linear_coefficients,evaluate_unit
BASE=Path(__file__).resolve().parent
PKG=BASE.parent/'sustaincity_iagent'
META=json.loads((BASE/'sources.json').read_text(encoding='utf8'))
ARCHES=('CHN','EU','IND','JPN','Permissive','US')
def verify(path,checksum):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=checksum:raise ValueError('Digest mismatch: '+path.name)
def environment(arch,acp):
    if arch not in ARCHES:raise ValueError(arch)
    source=PKG/'data'/'train_data.xlsx'
    verify(source,META['matrix'])
    cls=predict._load_env_class(arch,custom_env_module='sustaincity_iagent.env.ENV_'+arch)
    return cls(str(source),reward_mode=predict.IAS_TO_REWARD_MODE[acp.replace('ACP','Scenario')])
def coefficient_table(arch,acp,registry):
    """Read the separate, versioned product registry. No estimation of unobserved prices or factors."""
    verify(registry,META['registry'])
    reg=json.loads(registry.read_text(encoding='utf-8'))
    if reg['source']['sha256']!=META['matrix']:raise ValueError('Registry uses another matrix')
    rec=reg['archetypes'][arch]
    products={k:{**meta,**rec['products'][k]} for k,meta in reg['products'].items()}
    cost=reg['gross_cost_contract']['archetypes'][arch]['corrected_total_route_cost_2020USD_per_t']
    env=environment(arch,acp)
    try:
        cf=linear_coefficients(env.disposal_params,env.transport_params,{k:v['products'] for k,v in rec['routes'].items()},products,cost)
        if not np.isfinite(cf[MET].values).all():raise ValueError('Non-finite route coefficient')
        return cf
    finally:env.close()
def run_table(frame,variant,seed,registry):
    key=['iso3','ssp','year','acp','alignment']
    required=key+['policy_arch','eval_arch','strength','total_mass']+COMP
    if not set(required).issubset(frame.columns) or frame.empty or frame[required].isna().any().any():
        raise ValueError('Missing key, archetype, input or implementation factor')
    if not frame.year.isin([2030,2040,2050]).all() or not frame.alignment.isin(['HA','MA','LA']).all():
        raise ValueError('Use projection years and one of HA, MA, LA')
    if not frame.iso3.astype(str).str.fullmatch('[A-Z]{3}').all():
        raise ValueError('Use three-letter ISO keys')
    if not frame.policy_arch.isin(ARCHES).all() or not frame.eval_arch.isin(ARCHES).all():
        raise ValueError('Unknown policy or evaluation archetype')
    if (frame.groupby(['iso3','year','ssp','acp']).policy_arch.nunique()>1).any():
        raise ValueError('Regular decision archetype must be invariant across alignments')
    if frame.duplicated(key).any() or frame[key].isna().any().any():raise ValueError('Require unique complete keys')
    if (not frame.strength.isin([.6,.8,1.]).all() or not frame.loc[frame.alignment=='HA','strength'].eq(1.).all()
        or not frame.loc[frame.alignment=='LA','strength'].eq(.6).all()):
        raise ValueError('Invalid implementation factor')
    sortkey=['acp','policy_arch','year','iso3','ssp']
    if (frame.groupby(sortkey)[COMP+['total_mass']].nunique(dropna=False)>1).any().any():raise ValueError('Different inputs for the same decision')
    paths=list(META['ssp'])
    for a,ssp in frame[['acp','ssp']].drop_duplicates().itertuples(index=False):
        if META['ssp'].get(a)!=ssp:raise ValueError('Only the nine regular policies and the matching SSP are supported')
    cases=frame.drop_duplicates(sortkey).copy()
    cases['order']=cases.acp.map({k:i for i,k in enumerate(paths)})
    cases=cases.sort_values(['order','policy_arch','year','iso3'])
    if cases.empty:raise ValueError('No applicable cases')
    models={};envs={};coeff={}
    for a,arch in cases[['acp','policy_arch']].drop_duplicates().itertuples(index=False):
        record=META['models'].get(arch,{}).get(a)
        if not record:raise ValueError('No applicable policy for '+arch+' / '+a)
        path=PKG/'IAgents'/arch/record['file']
        verify(path,record['sha256'])
        models[a,arch]=PPO.load(str(path),device='cpu')
        envs[a,arch]=environment(arch,a)
    for arch in frame.eval_arch.unique():coeff[arch]=coefficient_table(arch,'ACP I',registry)
    seed_stream(seed);rows=[]
    try:
        for r in cases.itertuples(index=False):
            agent=r.acp,r.policy_arch
            comp={k:getattr(r,k) for k in COMP}
            t=transition(envs[agent],models[agent],comp,r.total_mass,variant)
            fields={k:getattr(r,k) for k in sortkey}
            fields.update(dict(zip(IPS,map(float,t['ip']))),observed_t=t['actual_mass'],seed=seed,variant=variant)
            fields.update({'observed_'+k:v for k,v in zip(COMP,t['actual'])})
            for k in ('raw_action','action'):
                fields.update({k+'_'+label:value for label,value in zip(IPS,map(float,t[k]))})
            rows.append(fields)
    finally:
        for env in envs.values():env.close()
    joined=frame.merge(pd.DataFrame(rows),on=sortkey,validate='m:1',sort=False)
    chunks=[]
    for arch,g in joined.groupby('eval_arch',sort=False):
        flow,raw,scaled,annual,net=evaluate_unit(g,coeff[arch])
        numeric=pd.DataFrame(np.column_stack([flow,raw,scaled,annual,net]),index=g.index,columns=['flow_'+k for k in ROUTES]+[p+k for p in ['raw_unit_','adj_unit_','raw_year_','adj_year_'] for k in MET])
        chunks.append(pd.concat([g,numeric],axis=1))
    return pd.concat(chunks).sort_index()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('variant',choices=['A_random_reset','B_fixed_input'])
    p.add_argument('input',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--registry',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    d=pd.read_csv(a.input,float_precision='round_trip')
    res=run_table(d,a.variant,a.seed,a.registry)
    res.to_csv(a.output,index=False,mode='x')
    print(len(res),'static, nationally re-evaluated records')
if __name__=='__main__':main()
