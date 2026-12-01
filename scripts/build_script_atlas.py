"""Build and cluster the Medieval & Early Modern European Script Taxonomy Atlas."""

from __future__ import annotations

import time
from pathlib import Path

from rediscover.ocr.script_atlas import build_european_script_atlas

if __name__ == "__main__":
    t0 = time.perf_counter()
    print("=== Building Medieval & Early Modern European Script Atlas ===", flush=True)
    atlas = build_european_script_atlas(lines_per_ms=10, benchmark_htr=True, n_clusters=6, data_root=Path("data"))
    pca = atlas.get("pca") or {}
    print(
        f"\nDone in {time.perf_counter()-t0:.1f}s: {len(atlas['manuscripts'])} MSS across {len(atlas['clusters'])} clusters | "
        f"PCA var={pca.get('explained_variance')} | silhouette={pca.get('silhouette')} | purity={pca.get('cluster_purity')}",
        flush=True,
    )
    print("\n=== CLUSTERS ===", flush=True)
    for cl in atlas["clusters"]:
        sig = ", ".join(f"{s['feature']}({s['z_score']:+.1f}σ)" for s in cl["signature"][:3])
        print(
            f"  [C{cl['cluster_id']+1}] {cl['name']} | n={cl['member_count']} | mix={cl['script_mix']} | "
            f"f1={cl['mean_tri_f1']} | cer={cl['mean_cer']} | abbrev={cl['mean_abbrev_density']:.3f} | sig=[{sig}]",
            flush=True,
        )
    print("\n=== RESEARCH TRACKS ===", flush=True)
    for tr in atlas["research_tracks"]:
        print(f"  {tr['title']} ({tr['manuscript_count']} MSS, scripts={tr['script_classes']}, mean_f1={tr['mean_tri_f1']})", flush=True)
