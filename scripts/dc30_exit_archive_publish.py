"""Publish only data/dc30_exit_archive/ on the upstream's independent data branch."""
import argparse,json,os,re,subprocess,sys,urllib.error,urllib.request
from pathlib import Path

REPO='njedu2023-prog/a-share-top3-data'
BRANCH='dc30-minute-archive'
# Do not allow file deletes, symlinks, executables or publication on main.
ALLOWED=re.compile(r'data/dc30_exit_archive/(?:(?:calendar|window_calendar|pools|coverage|research_coverage|budgets)/\d{8}\.json|runs/\d+-\d+\.json|(?:sessions|research_t)/\d{8}/minute/1min/(?:60\d{4}\.SH|00\d{4}\.SZ)\.csv)$')
def api(method,route,data=None,ignore_missing=False):
    req=urllib.request.Request('https://api.github.com/repos/'+REPO+'/git/'+route,
            data=None if data is None else json.dumps(data).encode(),method=method,
            headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'Accept':'application/vnd.github+json','User-Agent':'dc30-minute-archive'})
    try:
        with urllib.request.urlopen(req,timeout=45) as f:return json.load(f)
    except urllib.error.HTTPError as e:
        if e.code==404 and ignore_missing:return None
        raise RuntimeError('GitHub HTTP '+str(e.code)+' '+method+' '+route) from None
def git(p,*args):return subprocess.check_output(['git','-C',str(p),*args]).decode()
def main(a):
    if os.environ.get('GITHUB_REPOSITORY')!=REPO or os.environ.get('GITHUB_REF')!='refs/heads/main':raise ValueError('upstream main workflow only')
    ref=api('GET','ref/heads/'+BRANCH,ignore_missing=True)
    if a.cmd=='bootstrap':
        if not ref:
            sha=git(a.source,'rev-parse','HEAD').strip()
            if not re.fullmatch('[0-9a-f]{40}',sha):raise ValueError('invalid bootstrap source')
            api('POST','refs',{'ref':'refs/heads/'+BRANCH,'sha':sha})
        return
    assert ref
    parent=git(a.archive,'rev-parse','HEAD').strip()
    if ref['object']['sha']!=parent:raise ValueError('archive HEAD changed, retry from latest')
    files=git(a.archive,'ls-files','--others','--modified','--exclude-standard','-z','--','data/dc30_exit_archive/').split('\0')
    files=sorted(set(x for x in files if x))
    if not files:return
    tree=[]
    for f in files:
        if not ALLOWED.fullmatch(f):raise ValueError('unexpected archive path')
        p=a.archive/f
        if p.is_symlink() or p.resolve()!=a.archive.resolve()/f or not p.is_file(): raise ValueError('invalid or missing archive file')
        raw=p.read_bytes()
        # Text inline creates the tree and blobs in one call per batch.
        tree.append({'path':f,'mode':'100644','type':'blob','content':raw.decode('utf8')})
    old=api('GET','commits/'+parent)['tree']['sha']; group=[];size=0
    def flush(base,gs):return api('POST','trees',{'base_tree':base,'tree':gs})['sha']
    for r in tree:
        n=len(r['content'].encode())
        if size+n>1000000 and group:old=flush(old,group);group=[];size=0
        group.append(r);size+=n
    if group:old=flush(old,group)
    sha=api('POST','commits',{'message':'data(dc30): archive verified pool evidence','tree':old,'parents':[parent]})['sha']
    moved=api('PATCH','refs/heads/'+BRANCH,{'sha':sha,'force':False})
    if moved['object']['sha']!=sha:raise ValueError('archive ref did not advance to the intended commit')
    print('published',len(files),'files to',BRANCH,sha)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cmd',choices=['bootstrap','publish']);p.add_argument('--source',type=Path,default=Path('source'));p.add_argument('--archive',type=Path,default=Path('archive'));main(p.parse_args())
