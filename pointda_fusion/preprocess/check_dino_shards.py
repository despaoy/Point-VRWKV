"""Extract from a frozen roster or replay archived features on the original RGB and depth."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import torch
from transformers import AutoModel

reader = """
import h5py, json, numpy as np, sys
for path, key in json.load(sys.stdin):
    with h5py.File(path, 'r') as f:
        group = f[key].parent
        rgb = group['rgb'][:]
        depth = group['depth'][:]
        assert rgb.shape == (12,224,224,3) and depth.shape == (12,224,224)
        assert rgb.dtype == np.uint8 and np.isfinite(depth).all()
        sys.stdout.buffer.write(np.concatenate([rgb, (depth>0)[...,None]],-1).tobytes())
"""


@torch.inference_mode()
def check(args):
    torch.cuda.set_per_process_memory_fraction(.15)
    if torch.cuda.mem_get_info()[0] < 4*1024**3:
        raise RuntimeError('Insufficient available GPU memory for the archived batch size')
    net = AutoModel.from_pretrained(args.model,local_files_only=True).eval().cuda().bfloat16()
    mean = torch.tensor([.485,.456,.406],device='cuda')[:,None,None]
    std = torch.tensor([.229,.224,.225],device='cuda')[:,None,None]
    roster = json.loads(args.roster.read_text()) if args.roster else None
    for domain in ('modelnet','scannet','shapenet'):
        for split in (('test',) if args.test_all else ('train','test')):
            stem = f'{domain}_{split}'
            with (args.manifests/f'{stem}_pairs.csv').open(encoding='utf-8-sig') as stream:
                records = {}
                for record in csv.DictReader(stream):
                    row = int(record['point_row'])
                    if row in records:
                        raise ValueError(f'Duplicate point_row {row} in {stem}')
                    records[row] = record
            if roster is not None:
                selected = np.asarray(roster[stem],dtype=np.int64)
                if not len(selected) or not np.all(np.diff(selected)>0):
                    raise ValueError(f'Invalid frozen roster for {stem}')
                shards = [args.output/f'{stem}_{i:05}.npz' for i in range(0,len(selected),240)]
            else:
                shards = sorted(args.shards.glob(f'{stem}_*.npz'))
                if not args.test_all:
                    shards = [shards[0],shards[len(shards)//2],shards[-1]]
            for index,shard in enumerate(shards):
                if roster is not None:
                    ids = selected[240*index:240*(index+1)]
                else:
                    with np.load(shard) as f:
                        ids = f['rows'] if args.test_all else f['rows'][:6]
                        expected = f['features'][:len(ids)]
                        areas = f['area'][:len(ids)]
                paths = [(records[i]['h5_file'],records[i]['rgb_key']) for i in ids]
                buf = subprocess.check_output([args.reader_python,'-c',reader], input=json.dumps(paths).encode(),
                                             env=dict(os.environ,PYTHONPATH=args.reader_packages))
                images = np.frombuffer(buf,np.uint8).reshape(len(ids),12,224,224,4)
                outputs,coverage = [],[]
                for start in range(0,len(ids),6):
                    data = torch.from_numpy(images[start:start+6].copy().reshape(-1,224,224,4)).cuda()
                    rgb = data[:,:,:,:3].permute(0,3,1,2).float()/255
                    hidden = net(pixel_values=((rgb-mean)/std).bfloat16()).last_hidden_state
                    tokens = hidden[:,1+net.config.num_register_tokens:].float()
                    weights = torch.nn.functional.avg_pool2d(data[:,None,:,:,3].float(),16,16).flatten(2).transpose(1,2)
                    assert tokens.shape[1:]==(196,1024) and (weights.sum(1)>0).all()
                    feat = torch.stack([tokens.mean(1),(tokens*weights).sum(1)/weights.sum(1),hidden[:,0].float()],1)
                    actual = feat.reshape(-1,12,3,1024).half().cpu().numpy()
                    area = weights.mean(1).reshape(-1,12).cpu().numpy()
                    outputs.append(actual)
                    coverage.append(area)
                area = np.concatenate(coverage)
                features = np.concatenate(outputs)
                if roster is not None:
                    if not np.isfinite(features).all():
                        raise ValueError(f'Nonfinite output for {shard}')
                    np.savez(shard,rows=ids,features=features,area=area)
                    print(shard.name,len(ids),flush=True)
                    continue
                diff = np.abs(features.astype(float)-expected)
                print(json.dumps(dict(shard=shard.name,ids=ids.tolist(),area_mismatch=int((area!=areas).sum()),
                    mismatch=(diff!=0).sum((0,1,3)).tolist(),max_abs=diff.max((0,1,3)).tolist(),
                    peak_mib=round(torch.cuda.max_memory_allocated()/2**20))),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('model','manifests'):
        parser.add_argument('--'+key,type=Path,required=True)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--shards',type=Path)
    modes.add_argument('--roster',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--reader-python',default=sys.executable)
    parser.add_argument('--reader-packages',default=os.environ.get('PYTHONPATH',''))
    parser.add_argument("--test-all",action="store_true")
    args=parser.parse_args()
    if args.test_all and args.roster:
        parser.error("--test-all is for replay with --shards only")
    if args.roster:
        if not args.output or args.output.exists():
            parser.error('Extraction requires a new --output directory')
        dest=args.output
        dest.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as work:
            args.output=Path(work)/'shards'
            args.output.mkdir()
            check(args)
            args.output.rename(dest)
    else:
        check(args)
