# -*- coding: utf-8 -*-
"""
extract_and_add_heatmap_to_extended_77.py

元配信アーカイブ（28本）から yt-dlp でヒートマップ生データを取得し、
アンケートセグメント集計（analyze_correlation.py）と全く同一のアルゴリズム
（重なり秒数に応じた加重平均 hm_mean、区間最大値 hm_max、変動率 hm_volatility）を用いて
各Shorts動画の元配信対応区間 [start_sec, end_sec] のヒートマップ特徴量を算出して追加する。
"""

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import yt_dlp

PROJECT_ROOT = Path("/home/shota/work/year1")
HEATMAP_CACHE_DIR = PROJECT_ROOT / "data/raw/heatmap_cache"
HEATMAP_CACHE_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_CSV_77 = PROJECT_ROOT / "data/processed/extended_feature_matrix_77.csv"
TABLE_CSV_77 = PROJECT_ROOT / "docs/paper/tables/exp_extended_features_77.csv"


def get_heatmap_for_video(video_id: str):
    """キャッシュがあれば読み込み、なければyt-dlpで取得して保存"""
    cache_file = HEATMAP_CACHE_DIR / f"{video_id}_heatmap.json"
    if cache_file.exists():
        with open(cache_file, encoding="utf-8") as f:
            return json.load(f)
    
    ydl_opts = {"quiet": True, "skip_download": True}
    url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
        hm = info.get("heatmap")
        if hm:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(hm, f, ensure_ascii=False, indent=2)
            print(f"  [取得成功] {video_id}: {len(hm)} points")
            return hm
        else:
            print(f"  [ヒートマップなし] {video_id}")
            return None
    except Exception as e:
        print(f"  [取得失敗] {video_id}: {e}")
        return None


def compute_segment_heatmap(hm_points, seg_start: float, seg_end: float):
    """
    analyze_correlation.py と同一の重なり区間加重平均
    """
    if not hm_points:
        return np.nan, np.nan, np.nan
    
    values = []
    weights = []
    for h in hm_points:
        h_start = float(h["start_time"])
        h_end = float(h["end_time"])
        overlap = max(0.0, min(seg_end, h_end) - max(seg_start, h_start))
        if overlap > 0:
            values.append(float(h["value"]))
            weights.append(overlap)
            
    if values and sum(weights) > 0:
        values_arr = np.array(values)
        weights_arr = np.array(weights)
        mean_val = float(np.average(values_arr, weights=weights_arr))
        max_val = float(values_arr.max())
        volatility = float((max_val - mean_val) / (mean_val + 1e-6))
        return mean_val, max_val, volatility
    else:
        return np.nan, np.nan, np.nan


def main():
    print(f"Loading {FEATURE_CSV_77}...")
    df = pd.read_csv(FEATURE_CSV_77)
    origin_ids = df["origin_id"].unique()
    print(f"Total unique origin videos to fetch: {len(origin_ids)}")

    # 1. ヒートマップキャッシュの取得
    hm_dict = {}
    for idx, vid in enumerate(origin_ids, 1):
        print(f"[{idx}/{len(origin_ids)}] Fetching heatmap for {vid}...")
        hm = get_heatmap_for_video(vid)
        hm_dict[vid] = hm
        time.sleep(0.5)

    # 2. 各Shortsセグメントのヒートマップ特徴量を計算
    hm_means = []
    hm_maxs = []
    hm_vols = []

    for _, row in df.iterrows():
        vid = row["origin_id"]
        s = float(row["start_sec"])
        e = float(row["end_sec"])
        
        hm_pts = hm_dict.get(vid)
        m, mx, vol = compute_segment_heatmap(hm_pts, s, e)
        hm_means.append(m)
        hm_maxs.append(mx)
        hm_vols.append(vol)

    df["hm_mean"] = hm_means
    df["hm_max"] = hm_maxs
    df["hm_volatility"] = hm_vols

    print("\n=== ヒートマップ特徴量の集計結果 ===")
    print("欠損値数:")
    print(df[["hm_mean", "hm_max", "hm_volatility"]].isnull().sum())
    print("\n記述統計:")
    print(df[["hm_mean", "hm_max", "hm_volatility"]].describe().to_string())

    # Z-Scoreの追加（データセット内標準化）
    for col in ["hm_mean", "hm_max", "hm_volatility"]:
        df[f"{col}_zscore"] = (df[col] - df[col].mean()) / df[col].std()

    # CSVの上書き保存
    df.to_csv(FEATURE_CSV_77, index=False, encoding="utf-8-sig")
    print(f"\n✅ 保存完了: {FEATURE_CSV_77}")

    if TABLE_CSV_77.parent.exists():
        df.to_csv(TABLE_CSV_77, index=False, encoding="utf-8-sig")
        print(f"✅ 保存完了: {TABLE_CSV_77}")


if __name__ == "__main__":
    main()
