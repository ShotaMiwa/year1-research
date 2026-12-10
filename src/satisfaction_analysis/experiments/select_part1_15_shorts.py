# -*- coding: utf-8 -*-
"""
select_part1_15_shorts.py

新チャンネル (extended_feature_matrix_hiroyuki_ch.csv: 122件) から、
アライメント信頼度が高く、かつ動画尺 (segment_length_sec) のレンジに均等に幅を持たせた
15本のShortsを選定し、73件学習済みモデル (DT, RF, LR, SVM) の予測値を算出する。
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = "/home/shota/work/year1"
sys.path.insert(0, PROJECT_ROOT)

from src.satisfaction_analysis.constants import OUTLIER_SHORTS_IDS
from src.satisfaction_analysis.data_validator import load_and_validate_datasets

CORE3_FEATURES = ["question_ratio", "segment_length_sec", "comment_semantic_variance"]


def main():
    # 1. 73件学習データの読み込み
    _, df_shorts = load_and_validate_datasets()
    df_73 = df_shorts[~df_shorts["shorts_id"].isin(OUTLIER_SHORTS_IDS)].copy().reset_index(drop=True)
    y_73 = (df_73["like_rate"] >= df_73["like_rate"].median()).astype(int).values
    X_73 = df_73[CORE3_FEATURES].values

    # モデル学習 (73件)
    dt = DecisionTreeClassifier(max_depth=None, min_samples_leaf=3, random_state=42).fit(X_73, y_73)
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=4, random_state=42).fit(X_73, y_73)

    sc_73 = StandardScaler()
    X_73_z = sc_73.fit_transform(X_73)
    lr = LogisticRegression(C=1.0, random_state=42, max_iter=1000).fit(X_73_z, y_73)
    svm = SVC(kernel="linear", C=1.0, probability=True, random_state=42).fit(X_73_z, y_73)

    # 2. 新チャンネル122件からアライメント良好なものを対象に、動画尺で均等に15本選定
    df_new = pd.read_csv(os.path.join(PROJECT_ROOT, "data/processed/extended_feature_matrix_hiroyuki_ch.csv"))
    df_pool = df_new[df_new["align_score"] >= 0.50].copy()
    if len(df_pool) < 15:
        df_pool = df_new.copy()

    df_pool = df_pool.sort_values("segment_length_sec").reset_index(drop=True)
    indices = np.linspace(0, len(df_pool) - 1, 15, dtype=int)
    df_sel = df_pool.iloc[indices].copy().reset_index(drop=True)

    # 3. 予測値算出
    X_sel = df_sel[CORE3_FEATURES].values
    X_sel_z = StandardScaler().fit_transform(X_sel)  # 15本内でのドメイン標準化

    df_sel["pred_dt"] = dt.predict(X_sel)
    df_sel["prob_dt"] = np.round(dt.predict_proba(X_sel)[:, 1], 3)
    df_sel["pred_rf"] = rf.predict(X_sel)
    df_sel["prob_rf"] = np.round(rf.predict_proba(X_sel)[:, 1], 3)
    df_sel["pred_lr"] = lr.predict(X_sel_z)
    df_sel["prob_lr"] = np.round(lr.predict_proba(X_sel_z)[:, 1], 3)
    df_sel["pred_svm"] = svm.predict(X_sel_z)
    df_sel["prob_svm"] = np.round(svm.predict_proba(X_sel_z)[:, 1], 3)
    df_sel["url"] = "https://www.youtube.com/shorts/" + df_sel["shorts_id"]

    out_csv = os.path.join(PROJECT_ROOT, "data/processed/part1_selected_15_shorts.csv")
    df_sel.to_csv(out_csv, index=False, encoding="utf-8-sig")

    cols = ["shorts_id", "segment_length_sec", "align_score", "pred_dt", "pred_rf", "pred_lr", "pred_svm", "shorts_title"]
    print("=== 選定された第1部用 Shorts 15本 ===")
    print(df_sel[cols].to_string(index=False))
    print(f"\nSaved to {out_csv}")


if __name__ == "__main__":
    main()
