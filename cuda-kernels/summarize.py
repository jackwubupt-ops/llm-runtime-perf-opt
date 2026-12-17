"""Aggregate by median of run medians. Confirm matching sources and configurations."""
from pathlib import Path
from statistics import median
import json,csv,hashlib
runs=[json.loads(Path(f'measurements_{s}.json').read_text()) for s in range(7104,7107)]
for r in runs:
    assert len(r['results'])==78 and len(r['checks'])==113
    for name,h in r['environment']['source_hashes'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h
    assert r['environment']['peak_gbs']==runs[0]['environment']['peak_gbs']
    assert r['environment']['peak_fp32_tflops']==runs[0]['environment']['peak_fp32_tflops']
rows=[]
lookup={}
for trials in zip(*(r['results'] for r in runs)):
    a=trials[0]
    op,k,m,n=[a[f] for f in ['op','variant','m','n']]
    assert all((t['op'],t['variant'],t['m'],t['n'])==(op,k,m,n) and len(t['us'])==15 for t in trials)
    med=[median(t['us']) for t in trials]
    us=median(med)
    if k=='torch':base=us
    val=median(t['value'] for t in trials)
    pct=median(t['pct'] for t in trials)
    rec=dict(op=op,variant=k,m=m,n=n,run1_us=med[0],run2_us=med[1],run3_us=med[2],
             us=us,torch_us=base,speedup=base/us,metric=a['unit'],value=val,pct=pct,
             min_pct=min(t['pct'] for t in trials),max_pct=max(t['pct'] for t in trials))
    rows.append(rec)
    lookup[op,k,m]=rec
with open('summary.csv','w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    for a in rows:
        if a['m']!=8192 and a['variant']!='torch':
            print(a['m'],a['variant'],*(round(a[k],3) for k in ('us','torch_us','speedup','value','pct','min_pct','max_pct')))

