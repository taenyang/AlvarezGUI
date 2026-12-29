"""Resume the two explicitly approved V6 pilots, parallel by independent episode only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from itertools import groupby
import fcntl
import json
import os
from pathlib import Path
import sys
import threading
from urllib.parse import urlsplit

from dotenv import dotenv_values
from alvarezgui.osworld_rsi import save, read
from alvarezgui.osworld_quality import require
from alvarezgui.rsi_policy import POLICY

if __package__:
    from . import build_v6_dataset as build
else:
    import build_v6_dataset as build

tr = build.tr
PLATFORMS = {'android': (tr.ANDROID,build.HOME_PATCH_MANIFEST,5422), 'desktop': (tr.DESKTOP,build.V5_MANIFEST,3228)}


def pilot(root, platform):
    directory = root / ('host-v2-'+platform)
    manifest = read(directory/'manifest.json')
    fmt, source, _ = PLATFORMS[platform]
    require(manifest['platform']==platform and manifest['source_manifest']==source and manifest['output_format']==fmt
            and manifest['mode']=='teacher' and manifest['reviewed'] is True and manifest['limit']==10
            and manifest['sample_count']==10 and manifest['file']=='targets.jsonl'
            and manifest['script']==build.sha(Path(build.__file__).read_bytes())
            and manifest['transition']==build.sha(Path(tr.__file__).read_bytes())
            and manifest['prompt']==build.digest(build.PROMPT) and manifest['review_prompt']==build.digest(build.AUDIT),
            'wrong or unapproved pilot')
    rows=list(map(json.loads,build.checked(directory/'targets.jsonl',manifest['sha256']).splitlines()))
    require(len(rows)==10,'incomplete pilot')
    build.validate_rows(rows,fmt,'sft')
    tr.require_reviewed(rows)
    tr.verify_hashes(rows)
    return manifest


def load(platform):
    steps = build.android(build.CFS/'alvarez-data') if platform=='android' else build.desktop(build.VAR.resolve())
    episodes = [list(g) for _,g in groupby(steps,key=lambda s:s.episode)]
    require(len({ep[0].episode for ep in episodes})==len(episodes) and
            sum(s.row is not None for ep in episodes for s in ep)==PLATFORMS[platform][2], 'source episode mismatch')
    return episodes


def process(episode, fmt, dest, tok, stop, stripes, *, call=build.teacher_call, review=build.audit_label):
    # Serialize identical requests within a platform (shared home frames); do not share state across episodes.
    def audited(context, frames):
        if stop():
            raise InterruptedError('paused')
        return call(context, frames)
    def validate(context, steps, value):
        if stop():
            raise InterruptedError('paused')
        return review(context,steps,value)
    # Cache keys also depend on the preceding predictions. Episodes with the same initial image
    # and action are sequenced to avoid duplicate first requests.
    key=build.digest([episode[0].checksum,episode[0].action])
    with stripes[int(key[:8],16)%len(stripes)]:
        if stop():
            return 'paused', None
        try:
            rows=build.convert(episode,fmt,tok,cache=dest/'annotations',call=audited,review=validate)
            tr.require_reviewed(rows)
        except InterruptedError:
            return 'paused', None
        except ValueError as exc:
            msg=str(exc)
            if 'rejected or missing independent visual review:' in msg:
                return 'quarantined', msg.rsplit(': ',1)[-1]
            if 'unavailable' in msg:
                return 'unavailable', None
            raise
    return 'accepted', rows


def run(root, jobs):
    require(build.VAR.resolve() in root.parents, 'local var/ workspace required')
    config=dotenv_values(build.VAR/'platform.env')
    host=urlsplit(config.get('TEACHER_GATEWAY') or '').hostname
    require(host and (host.endswith(('.baidu.com','.baidu-int.com','.internal','.local')) or host=='localhost'),
            'unexpected teacher gateway')
    for k in ('TEACHER_GATEWAY','TEACHER_API_KEY'):
        require(config.get(k),'missing gateway setting')
        os.environ[k]=config[k]
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    with ExitStack() as stack:
        for name in PLATFORMS:
            lock=stack.enter_context((root/('host-v2-'+name)/'lock').open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pilots={k:pilot(root,k) for k in PLATFORMS}
        out=root/'full-reviewed'
        out.mkdir(mode=0o700,exist_ok=True)
        binding=dict(pilots={k:v['sha256'] for k,v in pilots.items()},script=build.sha(Path(__file__).read_bytes()),
                     reviewer=POLICY['visual_review']['teacher'],teachers=[build.Strategy().primary,build.Strategy().fallback],
                     gateway_host=host,transition=pilots['android']['transition'],converter=pilots['android']['script'])
        if (out/'binding.json').exists():
            require(read(out/'binding.json')==binding, 'changed batch configuration')
        else:
            save(out/'binding.json',binding)
        episodes={name:load(name) for name in PLATFORMS}
        tok=build.Tokenizer.from_file(str(build.TOKENIZER))
        stop_event=threading.Event()
        def stop():
            return stop_event.is_set() or (out/'STOP').exists()
        results=defaultdict(dict)
        def report(stage):
            data={}
            for name in PLATFORMS:
                groups=results[name]
                counts=Counter(status for status,_ in groups.values())
                data[name]=dict(total_episodes=len(episodes[name]),total_rows=PLATFORMS[name][2],
                    episodes=dict(counts), accepted_rows=sum(len(payload) for status,payload in groups.values() if status=='accepted'),
                    cached_steps=len(list((root/('host-v2-'+name)/'annotations').glob('*.json'))))
            save(out/'progress.json',dict(stage=stage,platforms=data))
        report('running')
        stripes=[threading.Lock() for _ in range(256)]
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures={}
            for i in range(max(map(len,episodes.values()))):
                for name,eps in episodes.items():
                    if i>=len(eps):
                        continue
                    future=pool.submit(process,eps[i],PLATFORMS[name][0],root/('host-v2-'+name),tok,stop,stripes)
                    futures[future]=(name,i)
            try:
                for future in as_completed(futures):
                    name,i=futures[future]
                    status,payload=future.result()
                    if status=='paused':
                        continue
                    results[name][i]=(status,payload)
                    report('running')
            except BaseException:
                stop_event.set()
                report('failed')
                raise
        for name,eps in episodes.items():
            directory=out/name
            groups=results[name]
            rows=[row for i,(status,payload) in sorted(groups.items()) if status=='accepted' for row in payload]
            dropped=[dict(episode=eps[i][0].episode,reason=status,request=payload)
                     for i,(status,payload) in sorted(groups.items()) if status!='accepted']
            save(directory/'excluded.json',dropped)
            if not rows:
                continue
            fmt=PLATFORMS[name][0]
            build.validate_rows(rows,fmt,'sft')
            tr.require_reviewed(rows)
            tr.verify_hashes(rows)
            blob=''.join(build.compact(r)+'\n' for r in rows).encode()
            (directory/'targets.tmp').write_bytes(blob)
            (directory/'targets.tmp').replace(directory/'targets.jsonl')
            save(directory/'manifest.json',dict(**{k:v for k,v in pilots[name].items() if k not in
                ('limit','sample_count','sha256','episodes','history_counts','outcomes')},limit=None, sample_count=len(rows),
                sha256=build.sha(blob),episodes=len({r['episode_id'] for r in rows}),
                history_counts=Counter(len(r['history_images']) for r in rows),
                outcomes=Counter(json.loads(r['conversations'][-1]['content'])['transition']['previous_outcome'] for r in rows),
                complete=len(groups)==len(eps) and not dropped))
        report('paused' if stop() else ('needs_review' if any(s!='accepted' for g in results.values() for s,_ in g.values()) else 'complete'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--jobs',type=int,default=6,choices=range(1,9))
    args=parser.parse_args()
    os.umask(0o077)
    run(args.root.resolve(),args.jobs)
