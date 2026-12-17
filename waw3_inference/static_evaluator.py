"""Independent static evaluator. No policy call, electricity scenario or fitted coefficient.
All masses and IPs must refer to the same case. Input units are tonnes and fractions.
"""
import numpy as np
import pandas as pd
GROUPS=[(3,10),(10,12),(12,14),(14,17),(17,20),(20,23),(23,26),(26,29)]
ROUTES=['open_burning','open_dumping','unsorted_incineration','unsorted_landfill',
'food_incineration','food_landfill','food_AD','food_composting','food_other_biotech','food_D&AF','food_sewer',
'glass_recycle','glass_landfill','metal_recycle','metal_landfill','paper_recycle','paper_incineration','paper_landfill',
'plastic_recycle','plastic_incineration','plastic_landfill','rubber_recycle','rubber_incineration','rubber_landfill',
'wood_recycle','wood_incineration','wood_landfill','yard_composting','yard_incineration','yard_landfill','other_landfill']
COMP='food glass metal paper plastic rubber wood yard other'.split()
IPS=['IP1','IP2','IP3']+[f'IP{i}_{j+1}' for i,(a,b) in enumerate(GROUPS,4) for j in range(b-a)]
MET=['ghg','net_cost','net_energy','resource_output']
def route_matrix(x,ip):
    """31 primary masses per tonne. An inactive, entirely uncontrolled row may omit downstream IPs."""
    x=np.asarray(x,dtype=np.float64);ip=np.asarray(ip,dtype=np.float64)
    if x.ndim!=2 or ip.shape!=(len(x),29) or x.shape[1]!=9:raise ValueError('Expected 9 shares and 29 IPs per row')
    if not np.isfinite(x).all() or (x<0).any() or np.any(abs(x.sum(1)-1.)>1.e-6):raise ValueError('Invalid fractions')
    silent=(ip[:,0]==0.)&np.isnan(ip[:,1:]).all(axis=1)
    active=~silent
    z=ip[active]
    if not np.isfinite(z).all() or np.any(z<0.) or np.any(z>1.):raise ValueError('Invalid IP')
    out=np.zeros((len(x),31))
    out[:,:2]=(1.-ip[:,0,None])*np.array([.3,.7])
    unsorted=z[:,0]*(1.-z[:,1]);sorted_mass=z[:,0]*z[:,1]
    out[active,2]=unsorted*z[:,2]
    out[active,3]=unsorted*(1.-z[:,2])
    for j,(a,b) in enumerate(GROUPS):
        if np.any(abs(z[:,a:b].sum(1)-1.)>1.e-6):raise ValueError(f'Invalid conditional allocation {a}:{b}')
        out[active,a+1:b+1]=(sorted_mass*x[active,j])[:,None]*z[:,a:b]
    out[active,-1]=sorted_mass*x[active,-1]
    if (out<0).any() or np.any(abs(out.sum(1)-1)>1.e-6):raise ArithmeticError('Primary mass imbalance')
    if np.any(abs(out[:,2:].sum(1)-ip[:,0])>1.e-6):raise ArithmeticError('Controlled throughput exceeds allocation')
    if np.any(abs(out[active,4:].sum(1)-sorted_mass)>1.e-6):raise ArithmeticError('Sorting capacity exceeded')
    return out
def linear_coefficients(disposal,transport,recipes,products,gross_cost):
    """Derive per-treated-tonne coefficients with identical route semantics to the MSW engine."""
    records=[]
    for j,r in enumerate(ROUTES):
        p=disposal[r]
        controlled=j>=2;sorted_=j>=4
        credit=(p['energy_output_carbon_reduction']+p['resource_output_carbon_reduction']) if controlled else 0.
        trans_ghg=transport['distance']*transport['carbon_per_ton_km']+transport.get('collect_carbon',0.) if controlled else 0.
        trans_energy=transport['distance']*transport['energy_per_ton_km']+transport.get('collect_energy_input',0.) if controlled else 0.
        if sorted_:
            trans_ghg+=transport.get('classify_carbon',0.)
            trans_energy+=transport.get('classify_energy_input',0.)
        ghg=p['energy_input_carbon']+p['op_carbon']-credit+trans_ghg
        energy_input=p['energy_input']+trans_energy
        revenue=sum(float(products[k]['price_usd2020_per_unit'])*val for k,val in recipes[r].items())
        output=sum(float(products[k]['energy_mj_per_unit'])*val for k,val in recipes[r].items())
        resource=sum(val for k,val in recipes[r].items() if products[k]['is_resource'])
        records.append(dict(route=r,ghg=ghg,net_cost=gross_cost[r]-revenue,net_energy=energy_input-output,resource_output=resource,
        gross_cost=gross_cost[r],economic_benefits=revenue,energy_input=energy_input,energy_output=output,logistics_ghg=trans_ghg,
        process_ghg=p['op_carbon'],energy_supply_ghg=p['energy_input_carbon'],avoided_energy_ghg=p['energy_output_carbon_reduction'] if controlled else 0.,
        avoided_material_ghg=p['resource_output_carbon_reduction'] if controlled else 0.,**{'product_'+k:q for k,q in recipes[r].items()}))
    return pd.DataFrame(records)
def evaluate_unit(frame,coeff):
    if not np.isfinite(frame.total_mass).all() or not frame.total_mass.gt(0).all():raise ValueError('Bad annual mass')
    if not frame.strength.isin([.6,.8,1.]).all():raise ValueError('Unsupported implementation strength')
    flux=route_matrix(frame[COMP].values,frame[IPS].values)
    if list(coeff.route)!=ROUTES:raise ValueError('Unexpected route order')
    raw=flux@coeff[MET].to_numpy(float)
    net=raw*frame.strength.to_numpy()[:,None]
    annual=frame.total_mass.to_numpy()[:,None]
    return flux,raw,net,raw*annual,net*annual
def replace_electricity(raw_ghg,static_debit,static_credit,new_debit,new_credit):
    """Positive debits and avoided magnitudes, all on the same pre-scaling basis."""
    return raw_ghg-static_debit+static_credit+new_debit-new_credit
