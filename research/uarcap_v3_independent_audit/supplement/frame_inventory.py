"""Read one authorized, immutable, non-composite pre-extracted visual TSV and ID list.
Stream only. Do not invoke this on caption or feature TSVs. No model or network.
"""
import argparse,hashlib,json,sys
from collections import Counter
from pathlib import Path

def inspect(path,manifest,frames=16):
    if frames<=0:raise ValueError('expected positive frame count')
    raw=manifest.read_bytes()
    ids=raw.decode('utf-8-sig').splitlines()
    if not ids or len(ids)!=len(set(ids)) or not all(ids):raise ValueError('invalid ID file')
    lookup=set(ids);seen=set();counts=Counter();widths=Counter()
    bad=[];digest=hashlib.sha256()
    with path.open('rb') as stream:
        for line,b in enumerate(stream,1):
            digest.update(b)
            row=b.rstrip(b'\r\n').split(b'\t')
            widths[len(row)]+=1
            key=row[0].decode('utf-8-sig')
            problems=[]
            if key not in lookup:problems.append('unknown_id')
            if key in seen:problems.append('duplicate_id')
            if len(ids)<line or key!=ids[line-1]:problems.append('order_differs_from_manifest')
            seen.add(key)
            if not key or len(row)<2:problems.append('broken_row')
            elif row[0]==row[-1]:problems.append('online_decode_branch')
            elif len(row)<frames+2:problems.append('single_image_branch')
            elif not all(row[2:]):problems.append('empty_frame_field')
            else:counts['video_branch_nonempty']+=1
            counts.update(problems)
            if problems:bad.append(dict(row=line,issues=problems))
    counts['missing_ids']=len(lookup-seen)
    return dict(visual_sha256=digest.hexdigest(),manifest_sha256=hashlib.sha256(raw).hexdigest(),
                manifest_n=len(ids),widths=dict(widths),counts=dict(counts),flags=bad,
                review=bool(bad or counts['missing_ids']),limits='Layout and IDs only. No decoding or pixel attestation. Check order against the caption TSV before inferring misalignment.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('visual_tsv',type=Path)
    p.add_argument('ids',type=Path)
    z=p.parse_args()
    out=inspect(z.visual_tsv,z.ids)
    print(json.dumps(out,indent=2))
    sys.exit(1 if out['review'] else 0)
