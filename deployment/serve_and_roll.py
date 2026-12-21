# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Four TP2 services and four disjoint BC owners; no parent training interactions."""
import argparse, fcntl, hashlib, json, os, socket, stat, subprocess, sys, time, traceback, urllib.request
from pathlib import Path
import config
from protocol import ROOT, MODEL, WEIGHTS, SUITE, task_plan
H=Path(__file__).resolve().parent;R=Path(ROOT)
HARNESS=Path(config.HARNESS_DIR);VARIANT=Path(config.VARIANT_DIR);DATASET=Path(config.DATASET);JUDGE=Path(config.JUDGE_DIR)
HTTP=urllib.request.build_opener(urllib.request.ProxyHandler({}))

def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(data,indent=2));os.replace(tmp,path)

def dump_shared_status(path, data):
    """Single-supervisor status write; no shared-volume rename or inode swap.

    The target shared volume does not support r+b. Its wb path preserves
    metadata/inode, verified on a filesystem fixture. This small status update is deliberately not
    atomic; readers may retry JSON reads. Training/result data use pack commits.
    """
    raw = json.dumps(data, indent=2).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        before = path.lstat()
    except FileNotFoundError:
        with path.open('xb') as handle:
            handle.write(raw)
        if path.read_bytes() != raw:
            raise OSError('Shared status readback mismatch')
        return
    if not stat.S_ISREG(before.st_mode):
        raise ValueError('Shared status must be a regular file, not a symlink')
    metadata = lambda info: (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid)
    previous = path.read_bytes()
    if metadata(path.lstat()) != metadata(before) or path.read_bytes() != previous:
        raise RuntimeError('Shared status changed before update')
    with path.open('wb') as handle:
        if metadata(os.fstat(handle.fileno())) != metadata(before):
            raise RuntimeError('Shared status identity changed at open')
        handle.write(raw)
    if metadata(path.lstat()) != metadata(before) or path.read_bytes() != raw:
        raise OSError('Shared status content or metadata verification failed')

def load_dataset():
    raw = DATASET.read_bytes()
    fingerprint = hashlib.sha256(raw).hexdigest()
    if fingerprint != SUITE['dataset_sha256']:
        raise ValueError('Dataset SHA does not match the selected suite')
    return [json.loads(line) for line in raw.splitlines() if line.strip()], fingerprint

def main(rank,resume_startup=False):
    import psutil
    if rank not in range(config.NODE_COUNT):
        raise ValueError(f'Node rank must be in 0..{config.NODE_COUNT - 1}')
    rows, dataset_fingerprint = load_dataset()
    local_root = Path(config.WORK_DIR) / f'node-{rank}'
    local_root.mkdir(parents=True, exist_ok=True)
    lock=(local_root/'services.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    receipt=R/'control'/f'node-{rank}'/'runtime.json'
    children={};status=dict(at=time.time(),host=socket.gethostname(),node_rank=rank,model=MODEL,phase='starting',processes={})
    if resume_startup:
        old=json.loads((local_root/'NODE_STATUS.json').read_text())
        assert old['node_rank']==rank and old['model']==MODEL
        assert set(old['processes'])=={'pack','helper'}, 'Only resume before any model was started'
        for identity in old['processes'].values():
            process=psutil.Process(identity['pid'])
            assert process.create_time()==identity['birth'] and process.status()!=psutil.STATUS_ZOMBIE
        status['processes']=old['processes'];status['startup_repair']='use_loopback_for_single_node_tp'
    def save():
        status['at']=time.time();dump(local_root/'NODE_STATUS.json',status);dump_shared_status(receipt,status)
    def spawn(name,args,extra=None):
        env=dict(os.environ,PYTHONPATH=str(H)+':'+str(HARNESS),PYTHONUNBUFFERED='1')
        if extra:env.update(extra)
        with (local_root/(name+'.log')).open('ab') as log:
            proc=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        children[name]=proc
        status['processes'][name]=dict(pid=proc.pid,birth=psutil.Process(proc.pid).create_time())
        save();return proc
    from recipe.common.runtime_identity import runtime_identity
    fingerprint=runtime_identity(HARNESS)['source_fingerprint']
    release_receipt = local_root / 'release.json'
    release = dict(fingerprint=fingerprint)
    if release_receipt.exists():
        if json.loads(release_receipt.read_text()) != release:
            raise ValueError('Node-local release identity changed')
    else:
        with release_receipt.open('x') as handle:
            json.dump(release, handle)
    keys=Path(config.SECRETS_DIR)
    token=Path(config.PACK_TOKEN_FILE);auth={'Authorization':'Bearer '+token.read_text().strip()}
    bind=config.BIND_HOST
    service_host = '127.0.0.1' if bind == '0.0.0.0' else bind
    helper=f'http://{service_host}:{config.HELPER_PORT}'
    pack=f'http://{service_host}:{config.PACK_PORT}'
    first_slot = rank * config.SERVICES_PER_NODE
    status.update(slots=list(range(first_slot, first_slot + config.SERVICES_PER_NODE)),question_count=sum(t['server_slot']//config.SERVICES_PER_NODE==rank for t in task_plan(rows)),concurrency_per_server=48,harness_fingerprint=fingerprint)
    settings=[]
    for i in range(config.SERVICES_PER_NODE):
        slot=first_slot+i;local=local_root/f'roll-{i}';local.mkdir(exist_ok=True)
        s=dict(run_root=ROOT,local_root=str(local),harness=str(HARNESS),dataset=str(DATASET),
               template=str(VARIANT/'template.yaml'),judge_dir=str(JUDGE),gateway_url=f'http://127.0.0.1:{config.GATEWAY_PORT_BASE+i}',
               main_url=f'http://127.0.0.1:{config.MODEL_PORT_BASE+i}',helper_url=helper,pack_url=pack,pack_token=str(token),
               judge_token=str(keys/config.LLM_TOKEN_FILE),slot=slot,model=MODEL,weights=WEIGHTS,effort=100,
               release_fingerprint=fingerprint,release_receipt=str(release_receipt),dataset_sha256=dataset_fingerprint,
               deployment_receipt=ROOT+f'/control/slot-{slot}/deployment-preflight-no-penalty-v2.json',bind_host=bind,helper_listen_port=config.HELPER_PORT)
        path=local/'settings.json'
        if path.exists():
            assert resume_startup and json.loads(path.read_text())==s, 'Frozen settings mismatch'
        else:path.write_text(json.dumps(s))
        settings.append(path)
    if not resume_startup:
        spawn('pack',[sys.executable,str(H/'group_commit.py'),'--shared',str(R/'committed-packs'/f'node-{rank}'),'--local',str(local_root/'pack-local'),
                      '--token-file',str(token),'--bind',bind,'--port',str(config.PACK_PORT),'--delay','5'],{'CUDA_VISIBLE_DEVICES':''})
        spawn('helper',[sys.executable,str(H/'shared_helper.py'),str(settings[0])],{'CUDA_VISIBLE_DEVICES':''})
    deadline=time.monotonic()+1800
    while True:
        try:
            for url in (pack,helper):
                with HTTP.open(urllib.request.Request(url+'/health',headers=auth),timeout=5) as f:assert f.status==200
            break
        except OSError:
            if time.monotonic()>deadline:raise TimeoutError('Pack/helper not ready')
            if any(p.poll() is not None for p in children.values()):raise RuntimeError('Helper startup failed')
            time.sleep(5)
    for i in range(config.SERVICES_PER_NODE):
        spawn(f'model-{i}',[sys.executable,'-m','vllm.entrypoints.openai.api_server','--host','127.0.0.1','--port',str(config.MODEL_PORT_BASE+i),
              '--model',WEIGHTS,'--served-model-name',MODEL,'--tensor-parallel-size','2','--dtype','bfloat16',
              '--max-model-len','262144','--max-num-seqs','48','--max-num-batched-tokens','8192','--gpu-memory-utilization','0.90',
              '--enable-prefix-caching','--enable-auto-tool-choice','--tool-call-parser','qwen3_coder','--reasoning-parser','qwen3',
              '--no-enable-log-requests'],{'CUDA_VISIBLE_DEVICES':f'{2*i},{2*i+1}','VLLM_HOST_IP':'127.0.0.1'})
    status['phase']='loading_models';save();ready=set();deadline=time.monotonic()+2400
    while len(ready)<config.SERVICES_PER_NODE:
        for i in range(config.SERVICES_PER_NODE):
            if i in ready:continue
            if children[f'model-{i}'].poll() is not None:raise RuntimeError(f'model-{i} exited before readiness')
            try:
                with HTTP.open(f'http://127.0.0.1:{config.MODEL_PORT_BASE+i}/v1/models',timeout=3) as f:m=json.load(f)
                assert MODEL in [x['id'] for x in m['data']]
                ready.add(i);spawn(f'boot-{i}',[sys.executable,str(H/'boot_ds.py'),'--settings',str(settings[i])],{'CUDA_VISIBLE_DEVICES':''})
                status['ready_services']=sorted(ready);status['phase']='live_preflight';save()
            except OSError:pass
        if time.monotonic()>deadline:raise TimeoutError('Model load deadline')
        time.sleep(5)
    status['phase']='preflight_and_rollout';save()
    while True:
        exited={n:p.returncode for n,p in children.items() if p.poll() is not None}
        if exited:
            status.update(phase='attention',exited=exited);save()
            # Never kill or duplicate healthy workers after another slot fails.
            if all(f'boot-{i}' in exited for i in range(config.SERVICES_PER_NODE)):return
        time.sleep(30)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--node-rank',type=int,choices=range(config.NODE_COUNT),required=True);p.add_argument('--resume-startup',action='store_true');a=p.parse_args()
    try:main(a.node_rank,a.resume_startup)
    except BaseException:
        dump(Path(config.WORK_DIR)/f'node-{a.node_rank}'/'SUPERVISOR_ERROR.json',dict(at=time.time(),error=traceback.format_exc()))
        raise
