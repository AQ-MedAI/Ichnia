# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Recover PID-claim publication gaps without restarting any live worker."""
import os,time
from pathlib import Path
WORKER = str(Path(__file__).resolve().with_name('worker_ds.py'))

def repaired_claim(claim,task,identity,owner):
    if claim is None or claim.get('owner')!=owner or claim.get('task')!=task:
        raise ValueError('Existing worker claim identity mismatch')
    state=claim.get('state')
    if state=='completed':return None
    if state=='attention' and claim.get('error')!='Unplanned dead worker; reconcile checkpoint before retry':
        raise ValueError('Live worker has unrelated attention state')
    if state not in ('running','attention'):raise ValueError('Unexpected existing worker state')
    if state=='running' and claim.get('worker_pid')==identity['pid'] and claim.get('worker_started')==identity['birth']:
        return None
    result=dict(claim,state='running',worker_pid=identity['pid'],worker_started=identity['birth'],worker_entry=WORKER,adopted_existing_worker=True,adoption_repair='v3',at=time.time())
    result.pop('error',None)
    return result

def unique_by_unit(workers):
    by={}
    for row in workers:
        if row['unit'] in by:raise ValueError('Duplicate live workers; require explicit fencing')
        by[row['unit']]=row
    return by

def reconcile(settings,rows,records,owner,settings_path):
    import psutil
    from common_ds import paths
    from protocol import task_plan
    tasks={t['unit']:t for t in task_plan(rows) if t['server_slot']==settings['slot']}
    root=os.stat('/');rootkey=(root.st_dev,root.st_ino);workers=[]
    # Old manager has exited and its exclusive manager lock is held by caller.
    # Only exact entrypoint/settings/unit tuples in this rootfs are eligible.
    for p in psutil.process_iter(['pid','cmdline','status']):
        args=p.info['cmdline'] or []
        if WORKER not in args or '--settings' not in args or '--unit' not in args:continue
        if args[args.index('--settings')+1]!=settings_path or p.info['status'] in ('zombie','dead'):continue
        try:
            st=os.stat(f'/proc/{p.pid}/root')
            if (st.st_dev,st.st_ino)!=rootkey:continue
            unit=int(args[args.index('--unit')+1]);assert unit in tasks
            workers.append(dict(pid=p.pid,birth=p.create_time(),unit=unit))
        except (OSError,psutil.NoSuchProcess):continue
    fixed=[]
    for unit,row in unique_by_unit(workers).items():
        task=tasks[unit];loc=paths(settings,task['trial'],task['variant'],unit)
        claim=records.read_json(loc['claim']);new=repaired_claim(claim,task,row,owner)
        if new is None:continue
        p=psutil.Process(row['pid'])
        if p.create_time()!=row['birth'] or p.status() in ('zombie','dead'):continue
        assert records.read_json(loc['claim'])==claim,'Claim changed during fenced reconciliation'
        records.put_json(loc['claim'],new)
        fixed.append(dict(unit=unit,pid=row['pid'],birth=row['birth'],old_state=claim.get('state'),old_pid=claim.get('worker_pid')))
    return fixed
