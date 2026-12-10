# -*- coding: utf-8 -*-
"""
generate_digest_video.py

アンケート第2部用：生配信1本の字幕(.vtt)・チャット(.json)・動画(.mp4)から、
1. トピック分割 (src/topic_segmentation)
2. 特徴量抽出 (UnifiedFeatureExtractor)
3. 満足度分類 (73件Shorts学習済みモデル)
4. 5〜10分の高満足度区間選定 (時系列順)
5. ffmpegによる切り抜き・結合
を一気通貫で実行する統合パイプライン（既存モジュールは一切変更しない）。
"""
import os
import sys
import shutil
import argparse
import subprocess
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = "/home/shota/work/year1"
TOPIC_SEG_DIR = os.path.join(PROJECT_ROOT, "src/topic_segmentation")
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, TOPIC_SEG_DIR)

from src.satisfaction_analysis.constants import OUTLIER_SHORTS_IDS
from src.satisfaction_analysis.data_validator import load_and_validate_datasets
from src.satisfaction_analysis.features.unified_feature_extractor import (
    UnifiedFeatureExtractor,
    parse_live_chat_json,
    parse_vtt_subtitles,
)

# 既存トピック分割モジュール（仕様変更なし）
from models.architecture import SegmentationModel
from models.inference import InferenceWrapper


CORE3_FEATURES = ["question_ratio", "segment_length_sec", "comment_semantic_variance"]


def segment_stream_with_topic_model(
    vtt_path: Path,
    chat_path: Path,
    checkpoint_path: Path,
    min_seg_sec: float = 20.0,
    max_seg_sec: float = 150.0,
) -> List[Tuple[float, float]]:
    """
    既存の SegmentationModel + InferenceWrapper を用いて配信をトピックセグメントに分割する。
    """
    subtitles, _ = parse_vtt_subtitles(vtt_path)
    if not subtitles:
        raise ValueError(f"字幕データが読み込めませんでした: {vtt_path}")

    chats = parse_live_chat_json(chat_path)
    # 発話単位（文・字幕ブロック）をまとめる（細かすぎる場合は約5秒以上になるよう連結）
    utterances: List[Tuple[float, float, str]] = []
    cur_s, cur_e, cur_t = None, None, []
    for s, e, txt in subtitles:
        if not txt.strip():
            continue
        if cur_s is None:
            cur_s, cur_e = s, e
            cur_t.append(txt.strip())
        elif (e - cur_s) < 6.0 and len("".join(cur_t)) < 40:
            cur_e = e
            cur_t.append(txt.strip())
        else:
            utterances.append((cur_s, cur_e, "".join(cur_t)))
            cur_s, cur_e, cur_t = s, e, [txt.strip()]
    if cur_s is not None:
        utterances.append((cur_s, cur_e, "".join(cur_t)))

    sentences = [u[2] for u in utterances]
    print(f"[Step 1] 発話ブロック数: {len(sentences)} 件")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Step 1] トピック分割モデルロード中 ({device}): {checkpoint_path}")
    model = SegmentationModel(use_comments_for_topic=True, fusion_method="average")
    state_dict = torch.load(str(checkpoint_path), map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)

    base_tokenizer = AutoTokenizer.from_pretrained("cl-tohoku/bert-base-japanese")

    class TokenTypeWrapper:
        def __init__(self, tok):
            self._tok = tok
        def __call__(self, *args, **kwargs):
            kwargs.setdefault("return_token_type_ids", True)
            return self._tok(*args, **kwargs)
        def __getattr__(self, name):
            return getattr(self._tok, name)

    tokenizer = TokenTypeWrapper(base_tokenizer)
    wrapper = InferenceWrapper(model=model, use_comments=True, fusion_method="average")

    # InferenceWrapper が期待するコメント辞書形式へ変換
    comment_dicts = [{"text": txt, "time": sec} for sec, txt in chats]
    scores, _ = wrapper.predict_scores(
        sentences=sentences,
        tokenizer=tokenizer,
        comments=comment_dicts if comment_dicts else None,
        device=device,
    )

    scores_arr = np.array(scores, dtype=float)
    threshold = float(np.mean(scores_arr) + 0.5 * np.std(scores_arr)) if len(scores_arr) > 0 else 0.0

    # 境界インデックスの決定（最小長・最大長を考慮）
    segments: List[Tuple[float, float]] = []
    seg_start = utterances[0][0]
    for i in range(len(utterances) - 1):
        cur_end = utterances[i][1]
        dur = cur_end - seg_start
        score = scores_arr[i] if i < len(scores_arr) else 0.0

        is_boundary = (score >= threshold and dur >= min_seg_sec) or (dur >= max_seg_sec)
        if is_boundary:
            segments.append((seg_start, cur_end))
            seg_start = utterances[i + 1][0]

    # 最終区間
    last_end = utterances[-1][1]
    if last_end - seg_start >= min_seg_sec or not segments:
        segments.append((seg_start, last_end))
    else:
        prev_s, _ = segments.pop()
        segments.append((prev_s, last_end))

    print(f"[Step 1] トピック分割完了: {len(segments)} セグメント生成")
    return segments


def train_satisfaction_classifier(model_name: str):
    """
    73件Shortsデータで満足度分類モデルを学習して返す。
    """
    _, df_shorts = load_and_validate_datasets()
    df_73 = df_shorts[~df_shorts["shorts_id"].isin(OUTLIER_SHORTS_IDS)].copy().reset_index(drop=True)
    y_73 = (df_73["like_rate"] >= df_73["like_rate"].median()).astype(int).values
    X_73 = df_73[CORE3_FEATURES].values

    scaler = None
    if model_name == "dt":
        clf = DecisionTreeClassifier(max_depth=None, min_samples_leaf=3, random_state=42).fit(X_73, y_73)
    elif model_name == "rf":
        clf = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=4, random_state=42).fit(X_73, y_73)
    elif model_name == "lr":
        scaler = StandardScaler()
        clf = LogisticRegression(C=1.0, random_state=42, max_iter=1000).fit(scaler.fit_transform(X_73), y_73)
    elif model_name == "svm":
        scaler = StandardScaler()
        clf = SVC(kernel="linear", C=1.0, probability=True, random_state=42).fit(scaler.fit_transform(X_73), y_73)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return clf, scaler


def select_digest_segments(
    df_scored: pd.DataFrame,
    target_min_sec: float = 300.0,
    target_max_sec: float = 600.0,
) -> pd.DataFrame:
    """
    高満足度確率スコアが高い順に合計 5〜10分 になるよう区間を選び、時系列順に並べ替える。
    """
    df_sorted = df_scored.sort_values(["pred_label", "pred_prob"], ascending=[False, False]).copy()
    selected_indices = []
    total_dur = 0.0

    for idx, row in df_sorted.iterrows():
        dur = float(row["segment_length_sec"])
        if total_dur + dur <= target_max_sec:
            selected_indices.append(idx)
            total_dur += dur
        if total_dur >= target_min_sec and row["pred_label"] == 0:
            break

    df_sel = df_scored.loc[selected_indices].sort_values("start_sec").reset_index(drop=True)
    print(f"[Step 4] 選定区間数: {len(df_sel)} 件, 合計尺: {total_dur:.1f} 秒 ({total_dur/60:.2f} 分)")
    return df_sel


def build_digest_video_ffmpeg(video_path: Path, df_sel: pd.DataFrame, out_dir: Path) -> Path:
    """
    ffmpeg を用いて選定区間を切り出し、1本のダイジェスト動画に結合する。
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg が見つかりません。WSLに `sudo apt install -y ffmpeg` 等で導入してください。")

    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    concat_list_path = out_dir / "concat_list.txt"
    out_video_path = out_dir / "digest_output.mp4"

    clip_paths = []
    for i, row in df_sel.iterrows():
        clip_p = clips_dir / f"clip_{i+1:02d}.mp4"
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{row['start_sec']:.2f}",
            "-to", f"{row['end_sec']:.2f}",
            "-i", str(video_path),
            "-c:v", "libx264", "-c:a", "aac",
            "-loglevel", "error",
            str(clip_p),
        ]
        subprocess.run(cmd, check=True)
        clip_paths.append(clip_p)

    with open(concat_list_path, "w", encoding="utf-8") as f:
        for cp in clip_paths:
            f.write(f"file '{cp.resolve()}'\n")

    concat_cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat_list_path),
        "-c", "copy", "-loglevel", "error",
        str(out_video_path),
    ]
    subprocess.run(concat_cmd, check=True)
    print(f"[Step 5] ダイジェスト動画生成完了: {out_video_path}")
    return out_video_path


def main():
    parser = argparse.ArgumentParser(description="生配信から高満足度ダイジェスト動画を自動生成する統合パイプライン")
    parser.add_argument("--stream-id", required=True, help="配信ID（出力フォルダ名）")
    parser.add_argument("--vtt", required=True, type=Path, help="字幕ファイル (.vtt)")
    parser.add_argument("--chat", required=True, type=Path, help="チャットJSONファイル (.json)")
    parser.add_argument("--video", type=Path, default=None, help="元動画ファイル (.mp4, 任意)")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(PROJECT_ROOT) / "models/topic_segmentation/epoch_2_step_1706",
        help="トピック分割モデルのチェックポイント",
    )
    parser.add_argument("--model", choices=["dt", "rf", "lr", "svm"], default="dt", help="満足度分類モデル (default: dt)")
    parser.add_argument("--target-min-sec", type=float, default=300.0, help="目標合計尺の下限秒 (default: 300)")
    parser.add_argument("--target-max-sec", type=float, default=600.0, help="目標合計尺の上限秒 (default: 600)")
    args = parser.parse_args()

    out_dir = Path(PROJECT_ROOT) / "data/processed/digest_clips" / args.stream_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: トピック分割
    segments = segment_stream_with_topic_model(args.vtt, args.chat, args.checkpoint)

    # Step 2: 特徴量抽出
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Step 2] 全セグメントの特徴量抽出中 ({device_str}, 全{len(segments)}件)...")
    extractor = UnifiedFeatureExtractor(device=device_str)
    o_chats = parse_live_chat_json(args.chat)
    o_subs, o_tokens = parse_vtt_subtitles(args.vtt)
    feat_rows: List[Dict] = []
    for idx, (s, e) in enumerate(segments, 1):
        feats = extractor.extract_features(o_chats, o_subs, o_tokens, s, e)
        feats["segment_id"] = idx
        feats["start_sec"] = round(s, 2)
        feats["end_sec"] = round(e, 2)
        feat_rows.append(feats)
        if idx % 50 == 0 or idx == len(segments):
            print(f"[Step 2] 進捗: {idx}/{len(segments)} セグメント完了")
    df_feats = pd.DataFrame(feat_rows)

    # Step 3: 満足度分類
    print(f"[Step 3] 満足度分類モデル ({args.model.upper()}) で推論中...")
    clf, scaler = train_satisfaction_classifier(args.model)
    X_seg = df_feats[CORE3_FEATURES].values
    if scaler is not None:
        X_seg = scaler.transform(X_seg)
    df_feats["pred_label"] = clf.predict(X_seg)
    df_feats["pred_prob"] = clf.predict_proba(X_seg)[:, 1]

    all_csv = out_dir / "all_segments_scored.csv"
    df_feats.to_csv(all_csv, index=False, encoding="utf-8-sig")
    print(f"[Step 3] 全セグメント評価結果を保存: {all_csv}")

    # Step 4: 高満足度区間の選定
    df_sel = select_digest_segments(df_feats, args.target_min_sec, args.target_max_sec)
    sel_csv = out_dir / "selected_segments.csv"
    df_sel.to_csv(sel_csv, index=False, encoding="utf-8-sig")
    print(f"[Step 4] 選定区間リストを保存: {sel_csv}")

    # Step 5: 動画カット・結合
    if args.video is not None:
        build_digest_video_ffmpeg(args.video, df_sel, out_dir)
    else:
        print("[Step 5] --video が未指定のため、タイムスタンプCSVの出力のみで完了しました。")


if __name__ == "__main__":
    main()
