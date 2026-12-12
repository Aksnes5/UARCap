"""CPU-only replay. Use python -B reference_sensitivity.py SNAPSHOT READY PTB_JAR [JAVA].
SNAPSHOT is an extracted 170dfcc and READY is an extracted 028e8bc. Emits JSON to stdout.
"""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
import hashlib
import json
import lzma
import math
import subprocess
import sys
import tempfile

SNAPSHOT = '170dfccb4e14be423ea1fe00d3ef41bbd4df4e1b'
INDEX = '0c787165c5429468e71b685a8ca03babfbd48caf7f969efedad19cd7a1ac4160'
JAR = '2fcb91bb7a111f93d71e264f4ee0e3afd19ba0dde6d21b38605088df9e940399'
ARMS = dict(Original='original', F4='f4_visual_only', F5='f5_qfes_joint')
LIBS = dict(FULL='videoufo_full', MSR='msrvtt_orig')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read_inputs(root, ready):
    a = root / 'research/uarcap_v3_live_status/public_artifacts'
    index = (a / 'index.json').read_bytes()
    assert sha(index) == INDEX
    entries = json.loads(index)['entries']
    ids = {s: (ready / 'manifests' / ('msrvtt_' + m + '.tsv')).read_text().splitlines()
           for s, m in [('test2990', 'test2990'), ('test2690', 'untouched2690')]}
    ids['dev300'] = ['datasets/MSRVTT-v2/videos/' + v + '.mp4'
                     for v in (ready / 'dev300_queries.txt').read_text().splitlines()]
    assert all(sorted(set(q)) == q for q in ids.values())
    assert list(map(len, ids.values())) == [2990, 2690, 300]
    assert sorted(ids['test2690'] + ids['dev300']) == ids['test2990']
    predictions, metrics, refs = {}, {}, None
    for lib, db in LIBS.items():
        for method, label in ARMS.items():
            tid = ('p0' if method == 'Original' else 'p2') + '__' + db + '__' + label + '__k7'
            e = entries[tid]

            def extract(k):
                b = (a / e[k]).read_bytes()
                assert sha(b) == e[k + '_sha256']
                return lzma.decompress(b)

            raw = extract('prediction_xz')
            m = json.loads(extract('metrics_xz'))
            assert sha(raw) == m['prediction_sha256'] == e['source_prediction_sha256']
            rows = json.loads(raw)
            assert sorted(v['image_name'] for v in rows) == ids['test2990']
            r = {v['image_name']: v['captions'] for v in rows}
            assert refs is None or r == refs
            refs = r
            predictions[lib, method] = {v['image_name']: v['prediction'] for v in rows}
            for s, q in ids.items():
                m1 = m['splits'][s]['per_sample_cider']
                assert sorted(m1) == q
                metrics[lib, method, s] = m1
    history = ready / 'research/original_paper_faithful_baseline/results'
    hist = {}
    for path in sorted(history.glob('textonly*/generated_captions.json')):
        b = path.read_bytes()
        rows = json.loads(b)
        assert len(rows) == len(refs) and {v['image_name']: v['captions'] for v in rows} == refs
        hist[path.parent.name] = sha(b)
    assert len(hist) == 8
    return ids, predictions, metrics, refs, hist


def normalize(texts, jar, java):
    assert sha(jar.read_bytes()) == JAR
    x = sorted(set(texts))
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'raw.txt'
        path.write_bytes(('\n'.join(i.replace('\n', ' ') for i in x) + '\n').encode())
        lines = subprocess.check_output([java, '-Xmx512m', '-Dfile.encoding=UTF-8', '-cp', str(jar),
                                         'edu.stanford.nlp.process.PTBTokenizer', '-preserveLines',
                                         '-lowerCase', str(path)]).decode().splitlines()
    assert len(lines) == len(x)
    drop = set(("'' ' " + chr(96)*2 + " " + chr(96) + " -LRB- -RRB- -LCB- -RCB- . ? ! , : - -- ... ;").split())
    return {k: tuple(i for i in v.split() if i not in drop) for k, v in zip(x, lines)}


def summary(keys, refs):
    counts = [Counter(refs[k]) for k in keys]
    return dict(n=len(keys), total=sum(map(len, (refs[k] for k in keys))),
                per_video=Counter(len(refs[k]) for k in keys),
                unique_per_video=Counter(map(len, counts)),
                duplicate_videos=sum(len(c) < sum(c.values()) for c in counts),
                excess_rows=sum(sum(c.values()) - len(c) for c in counts),
                largest_multiplicity=Counter(max(c.values()) for c in counts),
                mean_inverse_concentration=mean(sum(c.values())**2 / sum(n*n for n in c.values()) for c in counts),
                repeated_by_position=[sum(refs[k][i] in refs[k][:i] for k in keys) for i in range(20)],
                unique_sets=len({frozenset(c) for c in counts}))


def grams(words):
    for n in range(1, 5):
        yield from zip(*(words[j:] for j in range(n)))


def frequency_and_overlap(ids, refs):
    owners = defaultdict(list)
    for key in ids['test2990']:
        for sentence in set(refs[key]):
            owners[sentence].append(key)
    dev = set(ids['dev300'])
    pairs = Counter(p for o in owners.values() for p in combinations(o, 2))
    cross = {p: n for p, n in pairs.items() if (p[0] in dev) != (p[1] in dev)}
    max_overlap = {k: 0 for k in ids['test2690']}
    for (x, y), n in cross.items():
        k = y if x in dev else x
        max_overlap[k] = max(max_overlap[k], n)
    related = []
    for (x, y), n in sorted(cross.items(), key=lambda p: (-p[1], p[0])):
        if n < 5:
            break
        subset = set(refs[x]) & set(refs[y])
        related.append(dict(test=Path(y if x in dev else x).stem, dev=Path(x if x in dev else y).stem,
                            shared=n, distinct_video_frequencies=sorted(len(owners[t]) for t in subset)))
    groups = {}
    for lo, hi in [(1, 5), (6, 11), (12, 100000)]:
        shared = {t: o for t, o in owners.items() if lo <= len(t) <= hi and len(o) >= 2}
        groups[str(lo)] = dict(strings=len(shared), videos=len({i for o in shared.values() for i in o}),
                               cross_split_strings=sum(bool(dev.intersection(o)) and bool(set(o) - dev)
                                                       for o in shared.values()))
    common = sorted(owners, key=lambda t: (-len(owners[t]), t))[:5]
    top = [{'ptb': ' '.join(t), 'videos': len(owners[t])} for t in common]
    return max_overlap, dict(unique_strings=len(owners), shared_strings=sum(len(v) > 1 for v in owners.values()),
                max_shared_with_dev_by_test_video=Counter(max_overlap.values()),
                cross_split_at_least_five=related,
                shared_videos=len({k for v in owners.values() if len(v) > 1 for k in v}),
                empty_string_owners=len(owners.get((), [])),
                token_bands_by_lower_bound=groups, common=top,
                shared_sentence_pair_histogram=Counter(pairs.values()),
                cross_split_pair_histogram=Counter(cross.values()),
                top_pairs=[[Path(x).stem, Path(y).stem, n] for (x, y), n in sorted(
                    pairs.items(), key=lambda p: (-p[1], p[0]))[:5]])


def replay(s, keys, refs, predictions, metrics, tokens, max_overlap):
    # Duplicate removal within a video never changes its set of reference n-grams.
    df = Counter()
    for k in keys:
        df.update({g for r in set(refs[k]) for g in grams(r)})

    def vector(tokens1):
        v, norm = {}, [0.] * 5
        for g, count in Counter(grams(tokens1)).items():
            val = count * math.log(len(keys) / max(1, df[g]))
            v[g] = val
            norm[len(g)] += val * val
        return v, [math.sqrt(x) for x in norm], max(0, len(tokens1) - 1)

    def contribution(h, r):
        a, n, l = h
        b, m, k = r
        dot = [0.] * 5
        for g, x in a.items():
            if g in b:
                dot[len(g)] += min(x, b[g]) * b[g]
        return 250 * math.exp(-(l - k)**2 / 72) * sum(x/(y*z) for x, y, z in zip(dot, n, m) if y*z)

    effects = defaultdict(list)
    scores = defaultdict(list)
    max_error = 0.
    for key in keys:
        rs = refs[key]
        counts = Counter(rs)
        rv = {r: vector(r) for r in counts}
        cache, by_method = {}, {}
        for pair, pred in predictions.items():
            tok = tokens[pred[key]]
            if tok not in cache:
                hyp = vector(tok)
                cache[tok] = {r: contribution(hyp, v) for r, v in rv.items()}
            vals = cache[tok]
            all20 = sum(vals[r] for r in rs) / len(rs)
            dedup = sum(vals.values()) / len(vals)
            lib, method = pair
            max_error = max(max_error, abs(all20 - 100 * metrics[lib, method, s][key]))
            by_method[pair] = all20, dedup
            scores[lib+'_'+method].append((all20, dedup))
        for lib in LIBS:
            a, b = by_method[lib, 'F5']
            for base in ('Original', 'F4'):
                c, d = by_method[lib, base]
                effects[lib+'_F5_minus_'+base].append((a-c, b-d, len(counts)))
    assert max_error < 1e-7
    result = dict(max_abs_error=max_error, methods={}, contrasts={})
    for m, v in scores.items():
        result['methods'][m] = dict(raw=mean(x for x, y in v), dedup=mean(y for x, y in v))
    for name, v in effects.items():
        groups = {}
        for label, lo, hi in [('up_to_17', 1, 17), ('18_or_19', 18, 19), ('20', 20, 20)]:
            group = [(x, y) for x, y, n in v if lo <= n <= hi]
            if not group:
                continue
            groups[label] = dict(n=len(group), raw=mean(x for x, y in group), dedup=mean(y for x, y in group))
        result['contrasts'][name] = dict(raw=mean(x for x, y, n in v), dedup=mean(y for x, y, n in v),
            change=mean(y-x for x,y,n in v), mean_abs_shift=mean(abs(y-x) for x,y,n in v),
            shifted_videos=sum(abs(y-x)>1e-9 for x,y,n in v),
            strict_sign_reversals=sum(x*y<0 and min(abs(x),abs(y))>1e-9 for x,y,n in v),
            positive_to_negative=sum(x>1e-9 and y< -1e-9 for x,y,n in v),
            negative_to_positive=sum(y>1e-9 and x< -1e-9 for x,y,n in v), by_distinct_refs=groups)
        if s == 'test2690':
            tested = {}
            for threshold in (1, 3, 5, 6, 9):
                kept = [(x,y) for key,(x,y,n) in zip(keys,v) if max_overlap[key] < threshold]
                tested[threshold] = dict(kept=len(kept), raw=mean(x for x,y in kept),
                                         dedup=mean(y for x,y in kept))
            result['contrasts'][name]['omit_if_shared_with_one_dev_ge_fixed_IDF'] = tested
    return result


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable Python assertions')
    ids, preds, met, refs, hist = read_inputs(Path(sys.argv[1]), Path(sys.argv[2]))
    tok = normalize([x for v in refs.values() for x in v] + [x for v in preds.values() for x in v.values()],
                    Path(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else 'java')
    normalized = {k:[tok[r] for r in v] for k,v in refs.items()}
    max_overlap, overlap = frequency_and_overlap(ids, normalized)
    outcome = dict(snapshot=SNAPSHOT, public_index_sha256=INDEX, ptb_sha256=JAR,
                   prior_exact_reference_matches=hist, k=7, scope='exploratory, fixed predictions, CIDEr x100',
                   raw_reference_counts={s:summary(q, refs) for s,q in ids.items()},
                   ptb_reference_counts={s:summary(q, normalized) for s,q in ids.items()},
                   overlap=overlap,
                   replay={s:replay(s,q,normalized,preds,met,tok,max_overlap) for s,q in ids.items()})
    print(json.dumps(outcome, indent=2, ensure_ascii=False))
