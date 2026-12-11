"""Closed-session archive for DC30 only; runs inside the upstream data repository.
Raw data are from that repository's existing Tushare account. No trading or rankings.
"""
import argparse, collections, csv, datetime as dt, hashlib, io, json, math, os, re, sys, time
from pathlib import Path
import urllib.request
from zoneinfo import ZoneInfo

TZ=ZoneInfo('Asia/Shanghai')
START='20261202'
PIN='72cff92c6153a99ab403efb842ab7cd945ccb4d0'
REPO='njedu2023-prog/a-share-top3-data'
FIELDS='ts_code,trade_time,open,high,low,close,vol,amount'.split(',')
DAILY_BUDGET=42
CHUNK=16
def stamp():return dt.datetime.now(TZ).isoformat(timespec='seconds')
def day(s):
    d=dt.datetime.strptime(s,'%Y%m%d').date()
    if s!=d.strftime('%Y%m%d'):raise ValueError('invalid date')
    return d
def num(x):
    try:n=float(x);return n if math.isfinite(n) else None
    except (TypeError,ValueError):return None
def fetchj(p,default=None):return json.loads(p.read_bytes()) if p.exists() else default
def write(p,data):
    if isinstance(data,dict):data=(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False)+'\n').encode()
    if p.exists() and p.read_bytes()==data:return
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.partial');tmp.write_bytes(data);tmp.replace(p)
class Stop(Exception): pass
class API:
    def __init__(self,usage,today):
        self.usage=usage;self.stats=fetchj(usage,{'date':today,'requests':0});self.last=None
    def query(self,name,params,fields):
        if self.stats['requests']>=DAILY_BUDGET:raise Stop('DAILY_REQUEST_BUDGET')
        if self.last is not None:time.sleep(max(0,6-time.monotonic()+self.last))
        self.last=time.monotonic();self.stats['requests']+=1;write(self.usage,self.stats)
        # HTTPS only; secret never appears in URL, messages or receipts.
        body={'api_name':name,'token':os.environ['TUSHARE_TOKEN'],'params':params,'fields':','.join(fields)}
        req=urllib.request.Request('https://api.tushare.pro',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=32) as r:js=json.load(r)
        except Exception as e:raise Stop('PROVIDER_TRANSPORT_'+type(e).__name__) from None
        if js.get('code')!=0:raise Stop('PROVIDER_REJECTED_'+str(js.get('code')))
        table=js.get('data') or {};f=table.get('fields') or [];items=table.get('items') or []
        if set(f)!=set(fields) or len(f)!=len(fields) or len(items)>=8000 or any(len(v)!=len(f) for v in items):raise Stop('PROVIDER_FIELDS_OR_TRUNCATION')
        return [dict(zip(f,v)) for v in items]

def calendar(api,start,end):
    rows=api.query('trade_cal',{'exchange':'SSE','start_date':start,'end_date':end},['exchange','cal_date','is_open'])
    if any(r['exchange']!='SSE' or str(r['is_open']) not in ('0','1') for r in rows):raise Stop('CALENDAR_INVALID')
    ds={r['cal_date']:int(r['is_open']) for r in rows}
    wanted={(day(start)+dt.timedelta(days=n)).strftime('%Y%m%d') for n in range((day(end)-day(start)).days+1)}
    if len(ds)!=len(rows) or set(ds)!=wanted:raise Stop('CALENDAR_INCOMPLETE')
    return ds
def load_day(root,d,names):
    folder=root/d[:4]/d;m=fetchj(folder/'_meta.json',{})
    if m.get('resolved_trade_date')!=d:raise ValueError('main daily snapshot missing')
    jobs={r.get('key'):r for r in m.get('jobs',[])}
    vals={};hashes={}
    for name in names:
        p=folder/(name+'.csv');j=jobs.get(name,{})
        if j.get('status')!='ok' or not p.is_file():raise ValueError('source job or file incomplete')
        buf=p.read_bytes();z=list(csv.DictReader(io.StringIO(buf.decode('utf-8-sig'))))
        if len(z)!=j.get('rows') or not z or len(z)>=6000:raise ValueError('unverified daily row count')
        by={r['ts_code']:r for r in z}
        if len(by)!=len(z) or (name!='stock_basic' and any(r['trade_date']!=d for r in z)):raise ValueError('source rows duplicated or date mismatch')
        vals[name]=by;hashes[name]=hashlib.sha256(buf).hexdigest()
    return vals,hashes

def pool(raw,d,prev,opens):
    import build_source_rank_panel as m
    current,dh=load_day(raw,d,['daily','stk_limit','stock_basic'])
    old,ph=load_day(raw,prev,['daily','stk_limit'])
    selected=[];uncertain=[]
    for c,r in current['daily'].items():
        if not m.MAIN_CODE.fullmatch(c) or not m.valid_bar(r) or abs(float(r['high'])-float(r['close']))>m.CENT:continue
        ref,_=m.reference(r);lim=current['stk_limit'].get(c) or {};cap=m.pos(lim.get('up_limit'))
        if cap and abs(float(r['close'])-cap)>m.CENT:continue
        if ref and m.cents(r['close'])!=(m.cents(ref)*110+50)//100:continue
        if not cap or not ref or not m.pos(lim.get('down_limit')):uncertain.append(c);continue
        if not m.normal_limits(ref,lim) or float(r['low'])<float(lim['down_limit'])-m.CENT:continue
        e=current['stock_basic'].get(c) or {}
        if not e.get('market') or not e.get('name'):uncertain.append(c);continue
        if e['market']!='主板' or not m.regular_name(e['name']):continue
        age=m.ipo_state(e.get('list_date'),d,opens)
        if age=='unknown':uncertain.append(c);continue
        if age!='seasoned':continue
        pc=m.prior_class(c,e['list_date'],prev,old['daily'].get(c),old['stk_limit'].get(c),opens)
        if pc=='unknown':uncertain.append(c);continue
        if pc!='closed':selected.append(c)
    return dict(codes=sorted(selected),unresolved=sorted(uncertain),input_hashes={d:dh,prev:ph},complete=not uncertain)

def normalized(rows,d,codes):
    by={};s=day(d).isoformat()
    for r in rows:
        c=r['ts_code'];t=r['trade_time']
        if c not in codes or re.fullmatch(re.escape(s)+r' \d\d:\d\d:00',t) is None:raise Stop('WRONG_SYMBOL_OR_SESSION')
        tm=t[-8:-3]
        if not ('09:30'<=tm<='11:30' or '13:00'<=tm<='15:00') or int(tm[-2:])>59:raise Stop('INVALID_TIME')
        vals=[num(r[f]) for f in FIELDS[2:]]
        if any(v is None for v in vals) or min(vals)<0:raise Stop('INVALID_NUMERIC_DATA')
        o,h,l,cl,v,a=vals
        if v>0 and (min(o,cl,l,h)<=0 or not l<=min(o,cl)<=max(o,cl)<=h):raise Stop('INVALID_BAR')
        rec=by.setdefault(c,{})
        if t in rec:raise Stop('DUPLICATE_MINUTE')
        rec[t]={k:str(r[k]) for k in FIELDS}
    return by
def path_min(root,d,c):return root/'sessions'/d/'minute/1min'/(c+'.csv')
def store_bars(p,new):
    old={}
    if p.exists():
        with p.open(encoding='utf8') as f:old={r['trade_time']:r for r in csv.DictReader(f)}
    for t in old.keys()&new.keys():
        if any(float(old[t][x])!=float(new[t][x]) for x in FIELDS[2:]):raise Stop('EARLIER_QUOTE_REVISED')
    both={**new,**old}
    if both:
        s=io.StringIO();w=csv.DictWriter(s,fieldnames=FIELDS,lineterminator='\n');w.writeheader();w.writerows(both[k] for k in sorted(both));write(p,s.getvalue().encode())
    return both
def first_exit_bar(u,session):
    if session != u:return '09:31:00'
    return '10:20:00' if u >= '20261214' else '13:02:00'

def anchor_state(p,c,d,first,daily,lim):
    """Conservative acquisition stop, not a fill. Never skip a missing earlier minute."""
    if not daily or not lim:return 'UNKNOWN_DAILY'
    floor=num(lim.get('down_limit'));cap=num(lim.get('up_limit'));hi=num(daily.get('high'));lo=num(daily.get('low'))
    if floor is None or cap is None or hi is None or lo is None or not (0<floor<cap and lo<=hi):return 'UNKNOWN_DAILY'
    if hi==floor and lo==floor:return 'BLOCKED'
    if not p.exists():return 'MISSING_MINUTES'
    with p.open(encoding='utf8') as f:rs={r['trade_time'][-8:]:r for r in csv.DictReader(f)}
    for i in list(range(571,691))+list(range(781,898))+[900]:
        tm=f'{i//60:02}:{i%60:02}:00'
        if tm<first:continue
        r=rs.get(tm)
        if not r:return 'MISSING_MINUTES'
        if float(r['vol'])<=0:continue
        px=float(r['close' if i==900 else 'open'])
        if not lo-1e-7<=px<=hi+1e-7 or not floor-1e-7<=px<=cap+1e-7 or (i==900 and px!=num(daily.get('close'))):return 'INVALID_REFERENCE'
        if px>floor+1e-7:return 'VERIFIED_OPPORTUNITY'
    return 'BLOCKED'
def days_json(ds,d,t,u):
    return dict(D=d,T=t,U=u,exchange='SSE',provider='trade_cal',days=[{'cal_date':k,'is_open':v} for k,v in sorted(ds.items()) if d<=k<=u])
GRID={f'{i//60:02}:{i%60:02}:00' for i in (*range(571,691),*range(781,901))}
def research_full(p):
    if not p.is_file():return False
    with p.open() as f:return GRID <= {r['trade_time'][-8:] for r in csv.DictReader(f)}
def capture_t(arch,api,cohorts):
    # Only after all formal exit requests. This directory never supplies official prices.
    for t,d,f in sorted(cohorts,reverse=True):
        coverage=arch/'research_coverage'/(d+'.json')
        old=fetchj(coverage,{})
        if old.get('complete') and old.get('codes')==f['codes']:continue
        def path(c):return arch/'research_t'/t/'minute/1min'/(c+'.csv')
        def ready(c):return research_full(path(c)) or research_full(path_min(arch,t,c))
        missing=[c for c in f['codes'] if not ready(c)]
        ds=day(t).isoformat()
        for i in range(0,len(missing),CHUNK):
            if api.stats['requests']>=DAILY_BUDGET-3:break
            codes=missing[i:i+CHUNK]
            bars=normalized(api.query('stk_mins',dict(freq='1min',ts_code=','.join(codes),start_date=ds+' 09:30:00',end_date=ds+' 15:00:00'),FIELDS),t,codes)
            for c,vals in bars.items():store_bars(path(c),vals)
        gaps=[c for c in f['codes'] if not ready(c)]
        record=dict(D=d,T=t,codes=f['codes'],missing=gaps,complete=not gaps,expected_minutes=len(GRID))
        if {k:old.get(k) for k in record}!=record:write(coverage,dict(record,observed_at=stamp()))
def scan(ns,api,asof):
    arch,raw=ns.out,ns.raw;now=dt.datetime.now(TZ); start='20261101'
    last=(max(day(asof),now.date())+dt.timedelta(days=15)).strftime('%Y%m%d')
    # Full official grid (including holidays); no weekday guesses.
    # Reuse the single calendar request. Preserve the original pool/IPO lookback exactly.
    history_start=(day(asof)-dt.timedelta(days=210)).strftime('%Y%m%d')
    history=calendar(api,min(history_start,start),last)
    ds={k:v for k,v in history.items() if k>=start};opens=sorted(k for k,v in ds.items() if v)
    end=asof if asof!=now.strftime('%Y%m%d') or now.hour>=16 else (now.date()-dt.timedelta(days=1)).strftime('%Y%m%d')
    if asof==end and history.get(asof)==1:
        path=arch/'window_calendar'/(asof+'.json')
        sessions=sorted(k for k,v in history.items() if history_start<=k<=asof and v)[-120:]
        receipt=dict(schema='dc30.window-calendar.v1',D=asof,exchange='SSE',provider='trade_cal',
                     start=history_start,sessions=sessions)
        # Independent research evidence. A subsequent provider revision cannot replace it.
        if not path.exists():write(path,receipt)
    incomplete=[];active=[];research=[]; counts=collections.Counter()
    for j,d in enumerate(opens):
        if not START<=d<=end:continue
        if len(opens)<j+3:raise Stop('FUTURE_CALENDAR_INCOMPLETE')
        t,u=opens[j+1:j+3];cp=arch/'calendar'/(d+'.json');cd=days_json(ds,d,t,u)
        if cp.exists() and fetchj(cp)!=cd:raise Stop('CALENDAR_REVISION')
        write(cp,cd)
        fp=arch/'pools'/(d+'.json');f=fetchj(fp)
        if f is None or not f.get('complete'):
            try:
                p=pool(raw,d,opens[j-1],opens[:j+1]);f=dict(D=d,T=t,U=u,**p,source_main_sha=ns.main_sha,rule_commit=PIN,
                    captured_at=stamp(),timing='PRE_ENTRY' if now.strftime('%Y%m%d%H%M')<t+'0915' else 'RETROSPECTIVE')
                write(fp,f)
            except (OSError,ValueError,KeyError):incomplete.append(d); continue
        if not f['complete']:incomplete.append(d)
        if u<=end:active.append((u,d,f))
        if d>="20261207" and t<=end and f["complete"]:research.append((t,d,f))
    # Materialize outstanding requests in chronological order per cohort. Fresh U cohorts first.
    daycache={}
    def dq(sd):
        if sd not in daycache:
            try:daycache[sd]=load_day(raw,sd,['daily','stk_limit'])[0]
            except (OSError,ValueError,KeyError):daycache[sd]={}
        return daycache[sd]
    # per-run cap complements durable daily budget; repeated tasks share minutes per security/date.
    attempted=set()
    for u,d,f in sorted(active,reverse=True):
        cp=arch/'coverage'/(d+'.json');previous=fetchj(cp,{})
        if f['complete'] and previous.get('complete') and previous.get('codes')==f['codes']:continue
        cols=sorted(set(f['codes']+f['unresolved'])); outstanding=set(cols); tickets=dq(f['T']); attempts={}; unknown_history=set()
        for sd in [x for x in opens if u<=x<=end]:
            data=dq(sd);toprec={};retry=set()
            for c in sorted(outstanding):
                p=path_min(arch,sd,c)
                q=anchor_state(p,c,sd,first_exit_bar(u,sd),data.get('daily',{}).get(c),data.get('stk_limit',{}).get(c))
                if (not p.exists() or q=='MISSING_MINUTES') and (sd,c) not in attempted:retry.add(c)
            for g in range(0,len(retry),CHUNK):
                codes=sorted(retry)[g:g+CHUNK];attempted.update((sd,c) for c in codes)
                s=day(sd).isoformat()
                bars=normalized(api.query('stk_mins',{'freq':'1min','ts_code':','.join(codes),'start_date':s+' 09:30:00','end_date':s+' 15:00:00'},FIELDS),sd,codes)
                for c,vals in bars.items():store_bars(path_min(arch,sd,c),vals)
            for c in sorted(outstanding):
                p=path_min(arch,sd,c)
                q=anchor_state(p,c,sd,first_exit_bar(u,sd),data.get('daily',{}).get(c),data.get('stk_limit',{}).get(c))
                e=tickets.get('daily',{}).get(c) or {};cap=tickets.get('stk_limit',{}).get(c) or {}
                nofill=(num(e.get('vol'))==0 and num(e.get('amount'))==0) or (num(e.get('vol')) is not None and num(e['vol'])>0 and num(e.get('open')) is not None and num(e['open'])==num(cap.get('up_limit')))
                if not nofill and q not in ('BLOCKED','VERIFIED_OPPORTUNITY'):unknown_history.add(c)
                toprec[c]={'state':q,'file':p.exists(),'known_nonfill':nofill}
                if nofill or q=='VERIFIED_OPPORTUNITY':outstanding.remove(c)
            attempts[sd]=toprec
            if not outstanding:break
        # Coverage is for acquisition only. An unresolved earlier session is not declared a verified executable path.
        doc=dict(D=d,T=f['T'],U=u,codes=cols,complete=not(outstanding or unknown_history) and f['complete'],
            earlier_unverified=sorted(unknown_history),
            scope='acquisition only; first observed opportunity can stop further capture, earlier unverified prices stay unknown in settlement',
            per_session=attempts,still_tracking=sorted(outstanding))
        write(cp,doc);counts['cohorts_processed']+=1
    try:
        capture_t(arch,api,research);research_status='CHECKED'
    except (Stop,OSError,ValueError,KeyError) as exc:
        research_status=str(exc) if isinstance(exc,Stop) else type(exc).__name__
    return dict(research_t_status=research_status,status='PARTIAL_POOL_INPUTS' if incomplete else 'ARCHIVE_SCANNED',as_of=asof,pool_inputs_incomplete=incomplete,counts=dict(counts))
def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--asof',default='');p.add_argument('--main-sha',required=True);a=p.parse_args()
    sys.path.insert(0,str(a.model/'scripts'));today=dt.datetime.now(TZ).strftime('%Y%m%d');asof=a.asof or today
    if not re.fullmatch('[0-9a-f]{40}',a.main_sha) or day(asof)>day(today) or asof<START:raise ValueError('unsupported date or source')
    api=API(a.out/'budgets'/(today+'.json'),today)
    try:status=scan(a,api,asof)
    except Stop as e:status={'status':str(e),'as_of':asof}
    status.update(observed_at=stamp(),main_sha=a.main_sha,source=REPO,request_count_today=api.stats['requests'])
    write(a.out/'runs'/(os.environ.get('GITHUB_RUN_ID','local')+'-'+os.environ.get('GITHUB_RUN_ATTEMPT','1')+'.json'),status)
    print(json.dumps(status));return 0 if status['status']=='ARCHIVE_SCANNED' else 1
if __name__=='__main__':raise SystemExit(main())
