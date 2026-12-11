"""Reconstruct PointDA RGB classifier inputs from the archived twelve-view DINO shards."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import numpy as np


def unit(x, eps=1e-8):
    return x / np.linalg.norm(x,axis=-1,keepdims=True).clip(eps)


def build(shards, labels, domain, split):
    objects = []
    for path in sorted(shards.glob(f'{domain}_{split}_*.npz')):
        with np.load(path) as shard:
            ids = shard['rows']
            features = shard['features'].astype(np.float32)
            area = shard['area'].astype(np.float32)
        if features.shape!=(len(ids),12,3,1024) or area.shape!=(len(ids),12):
            raise ValueError(f'Unexpected shape in {path}')
        if not np.isfinite(features).all() or not np.isfinite(area).all() or (area<=0).any():
            raise ValueError(f'Invalid image features or area in {path}')
        pooled = np.einsum('bv,bvji->bji',area/area.sum(1,keepdims=True),unit(features))
        fg = unit(pooled[:,1]).astype(np.float16)
        bg = unit(pooled[:,1]-pooled[:,0]).astype(np.float16)
        cls = features[:,:,2]
        if split=='train':
            cls = unit((unit(cls,1e-9)*area[:,:,None]).sum(1),1e-9)
        else:
            cls = cls.astype(np.float16)
        objects.append((ids,cls,area,fg,bg))
    if not objects:
        raise FileNotFoundError(f'No shards for {domain} {split}')
    ids,cls,area,fg,bg = map(np.concatenate,zip(*objects))
    if ids.ndim!=1 or ids.dtype.kind not in 'iu' or len(np.unique(ids))!=len(ids) or (ids<0).any():
        raise ValueError('Expected unique nonnegative integer object IDs')
    order = ids.argsort()
    ids = ids[order]
    visual = dict(ids=ids,v=cls[order])
    if split=='train':
        visual['y'] = np.load(labels/domain/'train_label.npy').ravel().astype(int)[ids]
    else:
        visual['area'] = area[order]
    return visual,dict(ids=ids,fg=fg[order],bg=bg[order])


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shards',required=True,type=Path)
    parser.add_argument('--labels',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        staging=Path(work)/'data'
        for name in ('modelnet','scannet','shapenet'):
            for split,folder in [('train','seed42'),('test','scale')]:
                visual,parts=build(args.shards,args.labels,name,split)
                for rel,arrays in [(f'{folder}/{name}.npz',visual),(f'parts/{name}_{split}.npz',parts)]:
                    dest=staging/rel
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(dest,**arrays)
                    print(rel,len(arrays['ids']),digest(arrays['ids']),flush=True)
        staging.rename(args.output)
