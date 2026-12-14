"""Automatic Multi-Reference Role Pair Builder (Method C: MRRB).

Extracts positively supported (Subject, Action, Object, Direction) triples from official
multi-reference training captions (ZERO new human annotation) and pairs lexically similar
videos `(v, a)` vs `(u, b)` with strictly opposite / distinct visual roles.

Strict safeguards:
- Positive support required in each video's own official references (>= min_ref_support).
- Excludes semantic equivalence classes (e.g., man/guy/male, woman/lady/female).
- Excludes co-occurring relations (where `b`'s role also appears in `v`'s references, or
  `a`'s role also appears in `u`'s references).
- Enforces source isolation (`cluster(v) != cluster(u)` and both verified).
- Minimum independent source gate (`min_clean_sources=256`): fails fast with
  `FAILED_SCIENTIFIC` if insufficient clean role-binding sources exist.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from ..common.evcap_bridge import extract_content_words
from ..method_a_lcev.dispute_extractor import COMMON_VERBS

DIRECTION_PREPS = frozenset({"into", "onto", "from", "toward", "towards", "out", "over", "under", "behind", "through"})

EQUIVALENCE_CANONICAL: dict[str, str] = {
    "man": "person_male", "guy": "person_male", "boy": "person_male", "gentleman": "person_male", "male": "person_male",
    "woman": "person_female", "girl": "person_female", "lady": "person_female", "female": "person_female",
    "person": "person_generic", "someone": "person_generic", "somebody": "person_generic",
    "people": "group", "men": "group", "women": "group", "crowd": "group", "friends": "group",
    "car": "vehicle", "truck": "vehicle", "vehicle": "vehicle", "auto": "vehicle",
    "dog": "dog", "puppy": "dog", "hound": "dog",
    "cat": "cat", "kitten": "cat",
}


def canonicalize_entity(word: str) -> str:
    w = word.lower().strip()
    return EQUIVALENCE_CANONICAL.get(w, w)


@dataclass(frozen=True)
class RoleTuple:
    subject: str
    action: str
    obj: str
    direction: str
    canonical_subject: str
    canonical_obj: str


@dataclass(frozen=True)
class RoleBindingPair:
    pair_id: str
    video_v: str
    video_u: str
    source_cluster_v: str
    source_cluster_u: str
    caption_a: str
    caption_b: str
    role_a: RoleTuple
    role_b: RoleTuple
    lexical_overlap: float
    pair_relation_kind: str  # "swapped_subject_object" | "same_action_diff_role" | "direction_reversal"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_role_tuple(caption: str) -> RoleTuple | None:
    """Extract (subject, action, object, direction) from a single caption."""
    toks = re.findall(r"[a-z0-9']+", caption.lower())
    act_idx = -1
    for i, t in enumerate(toks):
        if t in COMMON_VERBS or (t.endswith("ing") and len(t) > 4):
            act_idx = i
            break
    if act_idx <= 0 or act_idx >= len(toks) - 1:
        return None

    subj_cand = extract_content_words(" ".join(toks[:act_idx]))
    obj_cand = extract_content_words(" ".join(toks[act_idx + 1 :]))
    if not subj_cand or not obj_cand:
        return None

    subj = subj_cand[-1]
    obj = obj_cand[0]
    direction = ""
    for t in toks[act_idx + 1 : min(len(toks), act_idx + 4)]:
        if t in DIRECTION_PREPS:
            direction = t
            break

    return RoleTuple(
        subject=subj,
        action=toks[act_idx],
        obj=obj,
        direction=direction,
        canonical_subject=canonicalize_entity(subj),
        canonical_obj=canonicalize_entity(obj),
    )


def extract_positively_supported_video_roles(
    references: Sequence[str],
    *,
    min_ref_support: int = 2,
) -> tuple[RoleTuple | None, str, set[tuple[str, str, str]]]:
    """Return dominant positively supported role, representative caption, and ALL observed roles."""
    counts: Counter[tuple[str, str, str, str]] = Counter()
    example_cap: dict[tuple[str, str, str, str], str] = {}
    example_tuple: dict[tuple[str, str, str, str], RoleTuple] = {}
    all_canonical_roles: set[tuple[str, str, str]] = set()

    for r in references:
        rt = extract_role_tuple(r)
        if rt is None:
            continue
        key = (rt.canonical_subject, rt.action, rt.canonical_obj, rt.direction)
        counts[key] += 1
        all_canonical_roles.add((rt.canonical_subject, rt.action, rt.canonical_obj))
        if key not in example_cap:
            example_cap[key] = str(r).strip()
            example_tuple[key] = rt

    if not counts:
        return None, "", all_canonical_roles

    best_key, best_cnt = counts.most_common(1)[0]
    req_sup = min(min_ref_support, len(references))
    if best_cnt < req_sup:
        return None, "", all_canonical_roles
    return example_tuple[best_key], example_cap[best_key], all_canonical_roles


def build_role_binding_pairs(
    video_ids: Sequence[str],
    references_by_vid: Mapping[str, Sequence[str]],
    video_to_cluster: Mapping[str, str],
    *,
    min_ref_support: int = 2,
    min_clean_sources_gate: int = 256,
    max_pairs_per_video: int = 2,
) -> dict[str, Any]:
    """Build source-isolated opposite-role pairs and evaluate Method C feasibility gate."""
    vid_roles: dict[str, tuple[RoleTuple, str, set[tuple[str, str, str]]]] = {}
    for vid in video_ids:
        cid = video_to_cluster.get(vid, "")
        if not cid or "UNVERIFIED::" in cid:
            continue
        rt, cap, all_roles = extract_positively_supported_video_roles(
            references_by_vid.get(vid, []), min_ref_support=min_ref_support
        )
        if rt is not None:
            vid_roles[vid] = (rt, cap, all_roles)

    # Index by action for fast O(N) pairing
    by_action: dict[str, list[str]] = {}
    for vid, (rt, _, _) in vid_roles.items():
        by_action.setdefault(rt.action, []).append(vid)

    pairs: list[RoleBindingPair] = []
    pair_count_by_vid: Counter[str] = Counter()
    used_pairs: set[tuple[str, str]] = set()

    for action, vids in sorted(by_action.items()):
        for i in range(len(vids)):
            v = vids[i]
            if pair_count_by_vid[v] >= max_pairs_per_video:
                continue
            rt_a, cap_a, all_a = vid_roles[v]
            cv = video_to_cluster[v]
            wa = set(extract_content_words(cap_a))

            for j in range(i + 1, len(vids)):
                u = vids[j]
                if pair_count_by_vid[u] >= max_pairs_per_video:
                    continue
                cu = video_to_cluster[u]
                if cv == cu:
                    continue  # Strict source isolation

                rt_b, cap_b, all_b = vid_roles[u]

                # Exclude semantically equivalent role tuples
                canon_a = (rt_a.canonical_subject, rt_a.action, rt_a.canonical_obj)
                canon_b = (rt_b.canonical_subject, rt_b.action, rt_b.canonical_obj)
                if canon_a == canon_b and rt_a.direction == rt_b.direction:
                    continue

                # Exclude co-occurring relations across multi-references
                if canon_b in all_a or canon_a in all_b:
                    continue

                # Classify relationship
                if (
                    rt_a.canonical_subject == rt_b.canonical_obj
                    and rt_a.canonical_obj == rt_b.canonical_subject
                    and rt_a.canonical_subject != rt_a.canonical_obj
                ):
                    rel_kind = "swapped_subject_object"
                elif canon_a == canon_b and rt_a.direction and rt_b.direction and rt_a.direction != rt_b.direction:
                    rel_kind = "direction_reversal"
                elif rt_a.canonical_subject == rt_b.canonical_subject or rt_a.canonical_obj == rt_b.canonical_obj:
                    rel_kind = "same_action_diff_role"
                else:
                    continue

                key_uv = (min(v, u), max(v, u))
                if key_uv in used_pairs:
                    continue
                used_pairs.add(key_uv)

                wb = set(extract_content_words(cap_b))
                lex_ov = len(wa & wb) / max(1, len(wa | wb))

                pairs.append(
                    RoleBindingPair(
                        pair_id=f"mrrb_{v}__{u}",
                        video_v=v,
                        video_u=u,
                        source_cluster_v=cv,
                        source_cluster_u=cu,
                        caption_a=cap_a,
                        caption_b=cap_b,
                        role_a=rt_a,
                        role_b=rt_b,
                        lexical_overlap=round(lex_ov, 6),
                        pair_relation_kind=rel_kind,
                    )
                )
                pair_count_by_vid[v] += 1
                pair_count_by_vid[u] += 1
                if pair_count_by_vid[v] >= max_pairs_per_video:
                    break

    unique_sources = {p.source_cluster_v for p in pairs} | {p.source_cluster_u for p in pairs}
    gate_passed = len(unique_sources) >= min_clean_sources_gate
    return {
        "gate_passed": gate_passed,
        "status": "PASS" if gate_passed else "FAILED_SCIENTIFIC",
        "min_clean_sources_gate": min_clean_sources_gate,
        "n_videos_with_supported_role": len(vid_roles),
        "n_pairs": len(pairs),
        "n_unique_independent_sources": len(unique_sources),
        "relation_kind_counts": dict(Counter(p.pair_relation_kind for p in pairs)),
        "pairs": pairs,
    }
