"""
Chia tập chống rò rỉ theo cấp giếng / mô hình (Group Split via Union-Find trên well_id, model_id, sha256, curve_hash).
Đảm bảo overlap == 0 trên mọi khóa: sample_id, well_id, model_id, sha256, curve_hash.
Cập nhật cột `split` trong `data/data_manifest_audited.csv` và khóa cứng `splits/locked_test_manifest.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List, Set

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def run_group_split(
    project_root: str = PROJECT_ROOT,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    manifest_csv = os.path.join(project_root, "data", "data_manifest_audited.csv")
    if not os.path.isfile(manifest_csv):
        raise FileNotFoundError(f"Chưa có {manifest_csv}. Hãy chạy scripts/audit_dataset.py trước.")

    df = pd.read_csv(manifest_csv)
    n = len(df)
    uf = _UnionFind(n)

    # Hợp nhất mọi mẫu dùng chung well_id, model_id, sha256, hoặc curve_hash vào cùng một cụm
    for key_col in ("well_id", "model_id", "sha256", "curve_hash"):
        seen: Dict[str, int] = {}
        for i, val in enumerate(df[key_col].astype(str).tolist()):
            if val in seen:
                uf.union(i, seen[val])
            else:
                seen[val] = i

    comp_map: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        comp_map[uf.find(i)].append(i)

    # Phân tầng theo (source_type, multi-label signature) ở cấp cụm
    strata_groups: Dict[str, List[List[int]]] = defaultdict(list)
    for comp_idxs in comp_map.values():
        src_counter = Counter(df.loc[comp_idxs, "source_type"].astype(str).tolist())
        dom_src = src_counter.most_common(1)[0][0]
        reg_counter = Counter(df.loc[comp_idxs, "regimes_multilabel"].astype(str).tolist())
        dom_reg = reg_counter.most_common(1)[0][0]
        strata_groups[f"{dom_src}__{dom_reg}"].append(comp_idxs)

    rng = np.random.default_rng(seed)
    split_arr = np.full(n, "train", dtype=object)

    # Đảm bảo tối thiểu 1 cụm giếng Volve nằm riêng ở locked_blind_test để đánh giá real_field độc lập
    forced_test_roots: Set[int] = set()
    volve_comps = [
        (r, idxs) for r, idxs in comp_map.items()
        if any(str(w).startswith("VOLVE_") for w in df.loc[idxs, "well_id"].tolist())
    ]
    if len(volve_comps) >= 3:
        volve_comps.sort(key=lambda kv: len(kv[1]))
        # Chọn cụm Volve nhỏ/trung bình (~20% số cửa sổ Volve) đưa vào locked_blind_test
        chosen_root = volve_comps[len(volve_comps) // 2][0]
        forced_test_roots.add(chosen_root)
        for i in comp_map[chosen_root]:
            split_arr[i] = "locked_blind_test"

    # Phân chia các cụm còn lại theo tỷ lệ 70/15/15 theo tầng
    target_val = int(round(n * val_ratio))
    target_test = int(round(n * (1.0 - train_ratio - val_ratio)))
    cur_val = int(np.sum(split_arr == "val"))
    cur_test = int(np.sum(split_arr == "locked_blind_test"))

    for stratum in sorted(strata_groups.keys()):
        comps = [c for c in strata_groups[stratum] if uf.find(c[0]) not in forced_test_roots]
        if not comps:
            continue
        order = rng.permutation(len(comps))
        comps_shuf = [comps[k] for k in order]

        if len(comps_shuf) == 1:
            # Nếu tầng chỉ có 1 cụm, giữ trong train (trừ khi cụm thực địa được ưu tiên)
            for i in comps_shuf[0]:
                split_arr[i] = "train"
            continue

        s_total = sum(len(c) for c in comps_shuf)
        s_test_target = int(round(s_total * (1.0 - train_ratio - val_ratio)))
        s_val_target = int(round(s_total * val_ratio))

        s_test = 0
        s_val = 0
        for comp in comps_shuf:
            sz = len(comp)
            if s_test < s_test_target and (cur_test < target_test or s_test == 0) and sz <= max(1, s_total // 2):
                lbl = "locked_blind_test"
                s_test += sz
                cur_test += sz
            elif s_val < s_val_target and (cur_val < target_val or s_val == 0) and sz <= max(1, s_total // 2):
                lbl = "val"
                s_val += sz
                cur_val += sz
            else:
                lbl = "train"
            for i in comp:
                split_arr[i] = lbl

    df["split"] = split_arr
    df.to_csv(manifest_csv, index=False, encoding="utf-8")

    # Kiểm chứng tuyệt đối overlap == 0 trên cả 5 khóa
    splits = ("train", "val", "locked_blind_test")
    overlaps: Dict[str, Dict[str, int]] = {}
    for col in ("sample_id", "well_id", "model_id", "sha256", "curve_hash"):
        sets = {s: set(df.loc[df["split"] == s, col].astype(str).tolist()) for s in splits}
        ov = {
            "train_vs_val": len(sets["train"] & sets["val"]),
            "train_vs_locked_blind_test": len(sets["train"] & sets["locked_blind_test"]),
            "val_vs_locked_blind_test": len(sets["val"] & sets["locked_blind_test"]),
        }
        overlaps[col] = ov
        for pair_name, cnt in ov.items():
            if cnt != 0:
                raise RuntimeError(f"Leakage detected on {col} ({pair_name}): {cnt}")

    split_summary = {}
    for s in splits:
        sub = df[df["split"] == s]
        split_summary[s] = {
            "count": int(len(sub)),
            "unique_well_ids": int(sub["well_id"].nunique()),
            "unique_model_ids": int(sub["model_id"].nunique()),
            "source_type_counts": {k: int(v) for k, v in sub["source_type"].value_counts().items()},
            "test_type_counts": {k: int(v) for k, v in sub["test_type"].value_counts().items()},
        }

    locked_ids = df.loc[df["split"] == "locked_blind_test", "sample_id"].astype(str).tolist()
    val_ids = df.loc[df["split"] == "val", "sample_id"].astype(str).tolist()
    train_ids = df.loc[df["split"] == "train", "sample_id"].astype(str).tolist()

    payload: Dict[str, Any] = {
        "version": "ge4141_group_split_v1",
        "created_at": datetime.now().isoformat(),
        "seed": seed,
        "grouping_keys": ["sample_id", "well_id", "model_id", "sha256", "curve_hash"],
        "total_unique_files": int(n),
        "total_connected_groups": int(len(comp_map)),
        "overlaps": overlaps,
        "split_summary": split_summary,
        "locked_blind_test_sample_ids": locked_ids,
        "val_sample_ids": val_ids,
        "train_sample_ids": train_ids,
    }
    raw_bytes = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    payload["manifest_sha256"] = hashlib.sha256(raw_bytes).hexdigest()

    os.makedirs(os.path.join(project_root, "splits"), exist_ok=True)
    out_json = os.path.join(project_root, "splits", "locked_test_manifest.json")
    with open(out_json, "w", encoding="utf-8") as jf:
        json.dump(payload, jf, indent=2, ensure_ascii=False)

    print(f"[SPLIT OK] Total={n} | Groups={len(comp_map)}")
    for s in splits:
        st = split_summary[s]
        print(f"  {s}: {st['count']} files | {st['unique_well_ids']} wells | sources={st['source_type_counts']}")
    print(f"  Overlaps verified ZERO on all 5 keys | manifest_sha256={payload['manifest_sha256']}")
    return payload


if __name__ == "__main__":
    run_group_split()
