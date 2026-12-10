# -*- coding: utf-8 -*-
"""
collect_hiroyuki_ch_shorts.py

指定チャンネル (@ひろゆき人生攻略ch/shorts) の全Shortsメタデータを取得し、
概要欄から元配信ID (origin_id) を抽出して保存する。
"""
import os
import re
import json
import subprocess
from pathlib import Path
import pandas as pd

PROJECT_ROOT = "/home/shota/work/year1"
OUT_DIR = Path(PROJECT_ROOT) / "data/raw/hiroyuki_ch"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNEL_URL = "https://www.youtube.com/@%E3%81%B2%E3%82%8D%E3%82%86%E3%81%8D%E4%BA%BA%E7%94%9F%E6%94%BB%E7%95%A5ch/shorts"
YT_DLP_BIN = "/home/shota/work/year1/.venv/bin/yt-dlp"

# 概要欄から YouTube の動画IDを抽出するパターン
YT_ID_PAT = re.compile(r'(?:youtube\.com/(?:live/|watch\?v=|shorts/)|youtu\.be/)([a-zA-Z0-9_-]{11})')


def main():
    jsonl_path = OUT_DIR / "shorts_metadata.jsonl"
    print(f"[1/2] {CHANNEL_URL} から全Shortsのメタデータを取得中...")

    cmd = [
        YT_DLP_BIN,
        "--ignore-errors",
        "--no-warnings",
        "--dump-json",
        CHANNEL_URL,
    ]
    with open(jsonl_path, "w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, text=True)

    print(f"[2/2] メタデータ解析中: {jsonl_path}")
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            desc = d.get("description", "") or ""
            m = YT_ID_PAT.search(desc)
            origin_id = m.group(1) if m else None

            views = d.get("view_count") or 0
            likes = d.get("like_count") or 0
            like_rate = (likes / views) if views > 0 else 0.0

            rows.append({
                "shorts_id": d.get("id"),
                "title": d.get("title"),
                "duration": d.get("duration"),
                "view_count": views,
                "like_count": likes,
                "like_rate": like_rate,
                "origin_id": origin_id,
                "upload_date": d.get("upload_date"),
            })

    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "shorts_with_origin.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    has_origin = df["origin_id"].notna().sum()
    n_unique_origins = df["origin_id"].dropna().nunique()
    print(f"完了: 全 {len(df)} 件取得, 元動画IDあり: {has_origin} 件 (ユニーク元配信数: {n_unique_origins} 本)")
    print(f"保存先: {csv_path}")


if __name__ == "__main__":
    main()
