"""Witness Comparison: align the same rare-term context across several manuscripts.

For a cluster, take one context window per witness (earliest dated first), tokenize with the
domain pack, and align every witness against the base witness with difflib. Tokens whose
surface differs but whose variant key (rasm / iotacism / medieval-Latin key) is identical are
labelled `variant` (orthographic / scribal drift) rather than `replace` (different word).
"""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

from rediscover.core.store import RediscoverStore
from rediscover.domains.registry import get_domain_pack


def _tok(pack: Any, text: str) -> list[tuple[str, str, str]]:
    out = []
    for surface, _s, _e in pack.tokenize(text):
        norm = pack.normalize(surface)
        if not norm:
            continue
        try:
            vk = pack.variant_key(norm) or norm
        except Exception:
            vk = norm
        out.append((surface, norm, vk))
    return out


def compare_witnesses(
    store: RediscoverStore,
    cluster_id: int,
    max_witnesses: int = 5,
    window_tokens: int = 12,
) -> dict[str, Any]:
    detail = store.cluster_detail(cluster_id)
    if not detail:
        raise ValueError(f"Cluster {cluster_id} not found")
    dom = detail["domain"]
    try:
        pack = get_domain_pack(dom)
    except ValueError:
        pack = get_domain_pack("arabic_premodern")

    date_ce = {
        r[0]: r[1]
        for r in store.conn.execute(
            "SELECT doc_id, date_ce FROM documents WHERE domain = ?", (dom,)
        ).fetchall()
    }
    seen: set[str] = set()
    picks: list[dict[str, Any]] = []
    for o in sorted(
        detail.get("occurrences", []),
        key=lambda x: (date_ce.get(x["doc_id"]) is None, date_ce.get(x["doc_id"]) or 0, x["doc_id"]),
    ):
        if o["doc_id"] in seen:
            continue
        seen.add(o["doc_id"])
        before = _tok(pack, o.get("context_before") or "")[-window_tokens:]
        target = _tok(pack, o.get("surface_form") or "")
        after = _tok(pack, o.get("context_after") or "")[:window_tokens]
        picks.append(
            {
                "doc_id": o["doc_id"],
                "date_ce": date_ce.get(o["doc_id"]),
                "date_ah": o.get("date_ah"),
                "region": o.get("region") or "",
                "tokens": before + target,
                "target_index": len(before),
                "after": after,
            }
        )
        if len(picks) >= max_witnesses:
            break
    if not picks:
        return {"cluster_id": cluster_id, "domain": dom, "witnesses": []}

    for p in picks:
        p["tokens"] = p["tokens"] + p.pop("after")

    base = picks[0]
    base_keys = [t[2] for t in base["tokens"]]
    witnesses: list[dict[str, Any]] = []
    for wi, p in enumerate(picks):
        keys = [t[2] for t in p["tokens"]]
        aligned: list[dict[str, Any]] = []
        if wi == 0:
            aligned = [
                {"text": t[0], "op": "target" if i == p["target_index"] else "equal"}
                for i, t in enumerate(p["tokens"])
            ]
            ratio = 1.0
        else:
            sm = SequenceMatcher(a=base_keys, b=keys, autojunk=False)
            ratio = round(sm.ratio(), 3)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == "equal":
                    for k in range(j2 - j1):
                        bt, wt = base["tokens"][i1 + k], p["tokens"][j1 + k]
                        op = "equal" if bt[1] == wt[1] else "variant"
                        if j1 + k == p["target_index"]:
                            op = "target"
                        aligned.append({"text": wt[0], "op": op, "base": bt[0] if op == "variant" else ""})
                elif tag in {"replace", "insert"}:
                    base_seg = " ".join(t[0] for t in base["tokens"][i1:i2])
                    for k in range(j1, j2):
                        op = "target" if k == p["target_index"] else ("replace" if tag == "replace" else "insert")
                        aligned.append({"text": p["tokens"][k][0], "op": op, "base": base_seg if tag == "replace" else ""})
                elif tag == "delete":
                    aligned.append({"text": "∅", "op": "delete", "base": " ".join(t[0] for t in base["tokens"][i1:i2])})
        witnesses.append(
            {
                "doc_id": p["doc_id"],
                "date_ce": p["date_ce"],
                "date_ah": p["date_ah"],
                "region": p["region"],
                "similarity_to_base": ratio,
                "tokens": aligned,
            }
        )
    return {
        "cluster_id": cluster_id,
        "domain": dom,
        "canonical_form": detail["canonical_form"],
        "base_witness": base["doc_id"],
        "witness_count": len(witnesses),
        "witnesses": witnesses,
        "legend": {
            "equal": "same word as base witness",
            "variant": "same variant key, different spelling (scribal / orthographic drift)",
            "replace": "different word at this position",
            "insert": "extra word not in base witness",
            "delete": "word(s) of the base witness missing here",
            "target": "the rare term itself",
        },
    }
