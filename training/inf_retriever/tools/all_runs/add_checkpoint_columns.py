"""Add "Checkpoint path" / "Saved steps" columns to the AMER Run Registry artifact (claude.ai/artifact/Xp5bfFV4cMqC3jvYi3xnpM).

The input is the PRISTINE registry HTML (built 2026-11-22, no checkpoint columns), kept next to this script as
registry_pristine_2026-11-22.html. The script patches exact strings in it, so it fails on an already-patched page: do not
feed it the live artifact. To refresh after moving/deleting checkpoints, just re-run it (the DATA rows keep their
2026-11-22 scores; to pick up newer runs, first regenerate the pristine page with build_registry.py + template.html).
Run on a login node (it lists /archive):
  OUT=/path/new.html python3 -I add_checkpoint_columns.py     # also writes /scratch/hc3337/tmp/reg_notin.json
  then publish new.html to the artifact URL (Artifact tool, same URL).
For each run it looks for the checkpoint dir on /scratch, then /archive (checkpoints/<dataset>/<run_id>/checkpoint, or
paper_repro_data/results/<model>/<ds>_inf/<name> for repro runs) and lists step-N dirs plus latest/best_dev_loss entries.
reg_notin.json = run dirs on disk that the registry does not list. /scratch/hc3337/tmp/ck_inv.tsv (optional) supplies RUN DONE status.
"""
import json,os,re,sys,time,datetime
sys.path.insert(0,os.path.dirname(__file__))
ROOT='/scratch/hc3337/projects/autoregressive'; ARCH='/archive/hc3337/projects/autoregressive'
src=open('/scratch/hc3337/projects/autoregressive/training/inf_retriever/tools/all_runs/registry_pristine_2026-11-22.html',encoding='utf8').read()
lines=src.split('\n')
D=json.loads(lines[111][len('const DATA = '):].rstrip(';'))

def steps_of(cdir):
    steps=[];extra=[]
    try: names=sorted(os.listdir(cdir))
    except OSError: return [],[]
    for n in names:
        p=os.path.join(cdir,n)
        if re.fullmatch(r'step-\d+',n): steps.append(int(n[5:]))
        elif n=='latest':
            tgt=os.readlink(p) if os.path.islink(p) else ''
            m=re.search(r'step-(\d+)',tgt)
            extra.append('latest→step-'+m.group(1) if m else 'latest')
            if not (os.path.exists(p) or os.path.exists(os.path.join(ROOT,tgt))): extra[-1]+=' (target missing)'
        elif n.endswith('.txt') or n.endswith('.log'): pass
        else: extra.append(n)
    return sorted(steps),extra

def dirsize(p):
    t=0
    for dp,dn,fn in os.walk(p):
        for f in fn:
            try: t+=os.lstat(os.path.join(dp,f)).st_size
            except OSError: pass
    return t

def candidates(e):
    rid,sec,name=e['run_id'],e['section'],e['name']
    if rid.startswith('repro_'):
        n2=re.sub(r'^(ambigqa|qampari)_','',name); model=n2.split('_')[0]
        ds='ambiguous_qe_inf' if sec=='AmbigQA' else 'qampari_inf'
        return [f'{ROOT}/paper_repro_data/results/{model}/{ds}/{n2}', f'{ARCH}/paper_repro_data/results/{model}/{ds}/{n2}']
    sd='ambigqa' if sec=='AmbigQA' else 'qampari'; o='qampari' if sd=='ambigqa' else 'ambigqa'
    out=[]
    for base in (ROOT,ARCH):
        for s in (sd,o): out.append(f'{base}/checkpoints/{s}/{rid}')
    return out

def short(p):
    return p.replace(ROOT+'/','') if p.startswith(ROOT) else p

claimed=set()
n_ok=0
for e in D:
    e['ck_path']='';e['ck_abs']='';e['ck_steps']='';e['ck_note']=''
    if e['mean']:
        e['ck_path']='—'; continue
    best=None
    for rd in candidates(e):
        if not os.path.isdir(rd): continue
        cd=rd+'/checkpoint' if os.path.isdir(rd+'/checkpoint') else rd
        st,ex=steps_of(cd)
        score=(bool(st) or any(x.startswith('best') for x in ex))
        if best is None or (score and not best[3]): best=(rd,cd,st,score,ex)
        if score: break
    if best is None:
        e['ck_path']='not on disk'; e['ck_steps']='—'; continue
    rd,cd,st,score,ex=best
    claimed.add(rd)
    e['ck_abs']=cd; e['ck_path']=short(cd)
    if st: txt=', '.join(str(s) for s in st)
    elif any(x.startswith('best') for x in ex): txt=''
    else: txt='none saved'
    keep=[x for x in ex if x!='step-0' or True]
    if keep: txt=(txt+' · ' if txt else '')+', '.join(keep)
    e['ck_steps']=txt
    if cd.startswith(ARCH): e['ck_note']='on /archive (login nodes only)'
    n_ok+=1
print('registry rows with a path:',n_ok,'of',sum(1 for e in D if not e['mean']))

# ---------- on-disk runs not in the registry ----------
reg_ids={e['run_id'] for e in D}|{e['name'] for e in D}
inv={}
try:
    for l in open('/scratch/hc3337/tmp/ck_inv.tsv'):
        f=l.rstrip('\n').split('\t')
        if len(f)>=6: inv[f[1]]=(f[5],f[3])
except OSError: pass
extra_rows=[]
def scan(base,label):
    if not os.path.isdir(base): return
    for sd in sorted(os.listdir(base)):
        sp=os.path.join(base,sd)
        if not os.path.isdir(sp) or sd in ('models',): continue
        for r in sorted(os.listdir(sp)):
            rd=os.path.join(sp,r)
            if not os.path.isdir(rd) or rd in claimed or r in reg_ids: continue
            cd=rd+'/checkpoint' if os.path.isdir(rd+'/checkpoint') else rd
            st,ex=steps_of(cd)
            has=bool(st) or any(x.startswith('best') for x in ex)
            m=os.stat(rd).st_mtime
            extra_rows.append(dict(name=r,ds=sd,loc=label,path=short(cd),steps=st,extra=ex,has=has,
                 gb=round(dirsize(cd)/1e9,1) if has else 0.0,age=round((time.time()-m)/86400,1),status=inv.get(r,('',''))[0]))
scan(ROOT+'/checkpoints','scratch'); scan(ARCH+'/checkpoints','archive')
# repro runs
for rr,lab in ((ROOT+'/paper_repro_data/results','scratch'),(ARCH+'/paper_repro_data/results','archive')):
  for model in (sorted(os.listdir(rr)) if os.path.isdir(rr) else []):
    if not os.path.isdir(f'{rr}/{model}'): continue
    for ds in sorted(os.listdir(f'{rr}/{model}')):
        for r in sorted(os.listdir(f'{rr}/{model}/{ds}')):
            rd=f'{rr}/{model}/{ds}/{r}'
            if rd in claimed or not os.path.isdir(rd): continue
            st,ex=steps_of(rd)
            extra_rows.append(dict(name=r,ds=ds,loc=lab,path=short(rd),steps=st,extra=ex,has=True,gb=round(dirsize(rd)/1e9,1),age=round((time.time()-os.stat(rd).st_mtime)/86400,1),status=''))
json.dump(extra_rows,open('/scratch/hc3337/tmp/reg_notin.json','w'),indent=0)
print('on disk, not in registry:',len(extra_rows))

# ---------- patch the HTML ----------
def rep(s,a,b):
    assert s.count(a)==1,(s.count(a),a[:60]); return s.replace(a,b)
lines[111]='const DATA = '+json.dumps(D,ensure_ascii=False)+';'
lines[113]=lines[113]  # glossary patched below
now=datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
out='\n'.join(lines)
out=rep(out,'const META = {"built": "2026-11-22 17:52"};','const META = {"built": "2026-11-22 17:52", "ck_scanned": "%s"};'%now)
out=rep(out,'    ["Selection", "", e => esc(e.sel)],\n','    ["Selection", "", e => esc(e.sel)],\n    ["Checkpoint path", "tags ck", e => e.ck_path ? `<code>${esc(e.ck_path)}</code>` : ""],\n    ["Saved steps", "tags", e => esc(e.ck_steps)],\n')
out=rep(out,'["Score dir", e.score_dir],','["Checkpoint dir", e.ck_abs ? e.ck_abs + (e.ck_note ? " (" + e.ck_note + ")" : "") : e.ck_path], ["Score dir", e.score_dir],')
out=rep(out,'e.sel, e.status, e.cp','e.sel, e.status, e.ck_path, e.ck_steps, e.cp')
out=rep(out,'table.reg td.tags { font-family','table.reg td.ck { min-width: 22rem; max-width: 34rem; overflow-wrap: anywhere; }\ntable.reg td.tags { font-family')
out=rep(out,'built ${esc(META.built)}</span>`','built ${esc(META.built)}</span><span>checkpoints scanned ${esc(META.ck_scanned)}</span>`')
gl_add='\\n- **Checkpoint path / Saved steps.** Where the run\'s checkpoints are on disk now, and which steps are saved there. Paths without a leading slash are relative to `/scratch/hc3337/projects/autoregressive/`; `/archive/...` paths are on the login-node-only archive. Repro runs keep a single `best_model` (the step in the Selection column). `not on disk` means the run directory was deleted. `none saved` means the directory exists but holds no checkpoint. Extra entries after the steps are `latest` (symlink), `best_dev_loss` and similar. Click a row for the absolute path.\\n'
assert out.count('\\n"; \nconst')==0
i=out.index('const GLOSSARY = "'); j=out.index('";\nconst META')
out=out[:j]+gl_add+out[j:]
open(os.environ.get('OUT','/scratch/hc3337/tmp/amer_run_registry.html'),'w',encoding='utf8').write(out)
print('written',len(out))
