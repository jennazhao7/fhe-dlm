"""CRC control for this run only. Every SSH call uses the existing master."""
import argparse, datetime as dt, hashlib, io, json, os, re, shlex, subprocess, tarfile, time
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'logs/decode_1128'
SOURCE='/groups/tjung/jzhao7/fhe-dlm/scratch/decodegrid_zmGIr6'
PROJECT='/groups/tjung/jzhao7/fhe-dlm'
WORK='results/plain/decode_1128_work'
CST=ZoneInfo('America/Chicago')
END=dt.datetime(2026,11,28,16,0,14,tzinfo=CST)
quote=shlex.quote

def remote(command,tag,stdin=None,timeout=60):
    prefix=['perl','-e','open my $f, ">>", "logs/pids.txt" or die $!; print $f "$$ decode grid SSH\\n"; close $f; alarm shift; exec @ARGV',str(timeout),'ssh','-S',str(Path.home()/'.ssh/cm/jzhao7@crcfe01.crc.nd.edu:22'),'-o','ControlMaster=no','-o','ProxyCommand=false','-o','BatchMode=yes','jzhao7@crcfe01.crc.nd.edu','cd '+PROJECT+' && '+command]
    with (D/(tag+'.out')).open('wb') as out, (D/(tag+'.err')).open('wb') as err:
        p=subprocess.run(prefix,input=stdin or b'',stdout=out,stderr=err,cwd=ROOT)
    if p.returncode:
        raise RuntimeError((D/(tag+'.out')).read_bytes()[-1500:].decode(errors='replace')+(D/(tag+'.err')).read_text()[-900:])
    return (D/(tag+'.out')).read_bytes()

def sync():
    # The archive is staged by CRC before transfer. Only complete atomic JSON results are eligible.
    blob=remote('set -e; cd '+WORK+'; files=$(ls *.json 2>/dev/null) || exit 0; tmp=$(mktemp ../../..'+ '/scratch/grid_pull_XXXXXX); tar -czf "$tmp" $files; sha256sum "$tmp"; cat "$tmp"; unlink "$tmp"', 'pull',timeout=100)
    m=re.search(rb'(?m)^([a-f0-9]{64})  [^\n]+\n',blob)
    if not m:
        print('No result files available');return
    data=blob[m.end():]
    if hashlib.sha256(data).hexdigest()!=m[1].decode():raise ValueError('archive checksum')
    raw=D/'raw';raw.mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as tar:
        for item in tar:
            assert re.fullmatch(r'[a-zA-Z0-9_.-]+\.json',item.name) and item.isfile()
            val=tar.extractfile(item).read()
            json.loads(val)
            (raw/item.name).write_bytes(val)
    print('Retrieved',len(list(raw.glob('*.json'))),'files')

def submit(plan,gpu,src):
    name=Path(plan).name
    assert re.fullmatch(r'[a-zA-Z0-9_-]+',name)
    assert dt.datetime.now(CST)<END, 'GPU submission deadline'
    data=Path(plan).read_bytes(); digest=hashlib.sha256(data).hexdigest()
    bus={1:'2F:00.0',2:'86:00.0'}[gpu]
    # The assigned card is requested by its RSMAP id. Scripts are immutable after submission.
    cmd=f"""set -e; mkdir -p {SOURCE}/plans; plan={SOURCE}/plans/{name}_{digest[:12]}; cat > "$plan.new"; echo "{digest}  $plan.new" | sha256sum -c -; mv "$plan.new" "$plan"; qstat -u jzhao7 && qsub -v GRID_SRC={src},GRID_PLAN="$plan",GRID_BUS={bus} {SOURCE}/job{gpu}.sh"""
    result=remote(cmd,'submit_'+name,data).decode()
    print(result)
    job=re.search(r'Your job (\d+)',result)
    if not job: raise ValueError('submission result')
    with (D/'jobs.tsv').open('a') as f:print(dt.datetime.now(CST).isoformat(),gpu,job[1],name,sep='\t',file=f)

def watch(jobs,seconds):
    if not all(j.isdigit() for j in jobs):raise ValueError('job id')
    jobs=' '.join(jobs)
    cmd=f"""end=$((SECONDS+{seconds})); while test $SECONDS -lt "$end"; do live=0; for j in {jobs}; do if qstat -j "$j" >/dev/null 2>&1; then live=1; fi; done; test "$live" = 1 || break; sleep 12; done; qstat -u jzhao7; for j in {jobs}; do echo "== $j"; tail -4 fhedlm_grid.o$j 2>/dev/null; ls -t {WORK}/*.$j.log 2>/dev/null | head -1 | xargs -r tail -2 | cut -c1-240; done; true"""
    print(remote(cmd,'watch',timeout=seconds+60).decode())

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('sync');w=sub.add_parser('watch');w.add_argument('seconds',type=int);w.add_argument('jobs',nargs='+')
    s=sub.add_parser('submit');s.add_argument('plan');s.add_argument('gpu',type=int);s.add_argument('--src',default=SOURCE)
    a=p.parse_args()
    if a.cmd=='sync':sync()
    elif a.cmd=='watch':watch(a.jobs,a.seconds)
    else:submit(a.plan,a.gpu,a.src)
