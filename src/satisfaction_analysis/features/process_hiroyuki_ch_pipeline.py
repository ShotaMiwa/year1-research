# -*- coding: utf-8 -*-
"""
process_hiroyuki_ch_pipeline.py

collect_hiroyuki_ch_shorts.py で収集した 388件のShorts（元動画IDあり）について、
1. ユニーク元配信(92本)の日本語字幕(.vtt)とライブチャット(.live_chat.json)を取得
2. Shortsの日本語字幕(.vtt)を取得
3. 字幕テキスト照合により元配信内の切り抜き区間 (start_sec, end_sec) を特定
4. UnifiedFeatureExtractor で全特徴量を抽出し、CSV保存
"""
import os
import re
import sys
import subprocess
from pathlib import Path
from difflib import SequenceMatcher
import numpy as np
import pandas as pd

PROJECT_ROOT = "/home/shota/work/year1"
sys.path.insert(0, PROJECT_ROOT)

from src.satisfaction_analysis.features.unified_feature_extractor import (
    UnifiedFeatureExtractor,
    parse_live_chat_json,
    parse_vtt_subtitles,
)

YT_DLP_BIN = "/home/shota/work/year1/.venv/bin/yt-dlp"
RAW_DIR = Path(PROJECT_ROOT) / "data/raw/hiroyuki_ch"
ORIGINS_DIR = RAW_DIR / "origins"
SHORTS_SUBS_DIR = RAW_DIR / "shorts_subs"
ORIGINS_DIR.mkdir(parents=True, exist_ok=True)
SHORTS_SUBS_DIR.mkdir(parents=True, exist_ok=True)


def download_origin_assets(origin_id: str):
    """元配信の日本語字幕(.vtt)とライブチャット(.live_chat.json)を取得（既存スキップ）"""
    vtt_candidates = list(ORIGINS_DIR.glob(f"{origin_id}*.vtt"))
    chat_candidates = list(ORIGINS_DIR.glob(f"{origin_id}*.live_chat.json"))
    if vtt_candidates and chat_candidates:
        return vtt_candidates[0], chat_candidates[0]

    url = f"https://www.youtube.com/watch?v={origin_id}"
    cmd = [
        YT_DLP_BIN,
        "--skip-download",
        "--ignore-errors",
        "--no-warnings",
        "--write-auto-sub",
        "--write-subs",
        "--sub-lang", "ja,live_chat",
        "--sub-format", "vtt",
        "-o", str(ORIGINS_DIR / f"{origin_id}.%(ext)s"),
        url,
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    vtt_candidates = list(ORIGINS_DIR.glob(f"{origin_id}*.vtt"))
    chat_candidates = list(ORIGINS_DIR.glob(f"{origin_id}*.live_chat.json"))
    vtt_p = vtt_candidates[0] if vtt_candidates else None
    chat_p = chat_candidates[0] if chat_candidates else None
    return vtt_p, chat_p


def download_short_vtt(shorts_id: str):
    """Shortsの日本語字幕(.vtt)を取得（既存スキップ）"""
    vtt_candidates = list(SHORTS_SUBS_DIR.glob(f"{shorts_id}*.vtt"))
    if vtt_candidates:
        return vtt_candidates[0]

    url = f"https://www.youtube.com/shorts/{shorts_id}"
    cmd = [
        YT_DLP_BIN,
        "--skip-download",
        "--ignore-errors",
        "--no-warnings",
        "--write-auto-sub",
        "--sub-lang", "ja",
        "--sub-format", "vtt",
        "-o", str(SHORTS_SUBS_DIR / f"{shorts_id}.%(ext)s"),
        url,
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    vtt_candidates = list(SHORTS_SUBS_DIR.glob(f"{shorts_id}*.vtt"))
    return vtt_candidates[0] if vtt_candidates else None


def normalize_text(txt: str) -> str:
    return re.sub(r'[\s、。！？!?.,「」『』（）()\n]+', '', txt)


def align_short_to_origin(short_vtt: Path, origin_vtt: Path, short_dur: float):
    """Shortsの字幕テキストを元配信の字幕ブロック列と照合し、(start_sec, end_sec, score) を返す"""
    s_subs, _ = parse_vtt_subtitles(short_vtt)
    o_subs, _ = parse_vtt_subtitles(origin_vtt)
    if not s_subs or not o_subs:
        return None

    short_text = normalize_text("".join(t for _, _, t in s_subs))
    if len(short_text) < 15:
        return None

    # 元配信を5秒刻みのスライディングウィンドウ（幅: short_dur）で照合
    dur = max(float(short_dur or 45.0), 15.0)
    max_t = o_subs[-1][1]
    best_score = 0.0
    best_range = None

    # 高速化のため、まず短いアンカー文字列(先頭15文字)が含まれる付近を優先探索、なければ粗探索
    anchor = short_text[:15]
    candidate_starts = []
    for s, e, txt in o_subs:
        if anchor[:6] in normalize_text(txt):
            candidate_starts.append(max(0.0, s - 5.0))

    if not candidate_starts:
        candidate_starts = list(np.arange(0.0, max(1.0, max_t - dur + 1.0), 10.0))

    for st in candidate_starts:
        ed = st + dur + 5.0
        win_txt = normalize_text("".join(t for s, e, t in o_subs if not (e <= st or s >= ed)))
        if not win_txt:
            continue
        score = SequenceMatcher(None, short_text, win_txt).ratio()
        if score > best_score:
            best_score = score
            best_range = (st, st + dur)

    if best_range is None or best_score < 0.40:
        return None
    return best_range[0], best_range[1], best_score


def main():
    df = pd.read_csv(RAW_DIR / "shorts_with_origin.csv")
    df_valid = df[df["origin_id"].notna()].copy().reset_index(drop=True)
    unique_origins = df_valid["origin_id"].unique().tolist()
    print(f"=== 処理対象: Shorts {len(df_valid)}件 / ユニーク元配信 {len(unique_origins)}本 ===")

    # 1. 元配信の字幕・チャット取得
    origin_assets = {}
    for i, oid in enumerate(unique_origins, 1):
        vtt_p, chat_p = download_origin_assets(oid)
        if vtt_p and chat_p:
            origin_assets[oid] = (vtt_p, chat_p)
        if i % 10 == 0 or i == len(unique_origins):
            print(f"[元配信取得] {i}/{len(unique_origins)} 完了 (字幕+チャット両方あり: {len(origin_assets)}本)")

    # 2. アライメント & 特徴量抽出
    extractor = UnifiedFeatureExtractor()
    parsed_cache = {}
    results = []
    for idx, row in df_valid.iterrows():
        sid = row["shorts_id"]
        oid = row["origin_id"]
        if oid not in origin_assets:
            continue
        origin_vtt, origin_chat = origin_assets[oid]
        short_vtt = download_short_vtt(sid)
        if not short_vtt:
            continue

        aligned = align_short_to_origin(short_vtt, origin_vtt, row["duration"])
        if not aligned:
            continue
        st, ed, sim_score = aligned

        if oid not in parsed_cache:
            o_chats = parse_live_chat_json(origin_chat)
            o_subs, o_tokens = parse_vtt_subtitles(origin_vtt)
            parsed_cache[oid] = (o_chats, o_subs, o_tokens)
        o_chats, o_subs, o_tokens = parsed_cache[oid]

        feats = extractor.extract_features(o_chats, o_subs, o_tokens, st, ed)
        feats["shorts_id"] = sid
        feats["origin_id"] = oid
        feats["start_sec"] = round(st, 2)
        feats["end_sec"] = round(ed, 2)
        feats["align_score"] = round(sim_score, 4)
        feats["like_rate"] = row["like_rate"]
        feats["view_count"] = row["view_count"]
        feats["like_count"] = row["like_count"]
        feats["shorts_title"] = row["title"]
        results.append(feats)

        if len(results) % 10 == 0:
            print(f"[抽出進捗] 成功 {len(results)}件 (現在 {idx+1}/{len(df_valid)})")

    out_df = pd.DataFrame(results)
    out_csv = Path(PROJECT_ROOT) / "data/processed/extended_feature_matrix_hiroyuki_ch.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n=== 全工程完了: {len(out_df)} 件の特徴量マトリクスを保存しました -> {out_csv} ===")


if __name__ == "__main__":
    main()
