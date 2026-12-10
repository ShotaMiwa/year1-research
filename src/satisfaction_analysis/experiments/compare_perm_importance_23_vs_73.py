# -*- coding: utf-8 -*-
"""
compare_perm_importance_23_vs_73.py

23件（アンケート）と73件（Shorts）のそれぞれについて、
RFおよびDTの全11特徴量 Permutation Importance を算出し、比較表を作成する。
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.inspection import permutation_importance

PROJECT_ROOT = "/home/shota/work/year1"
sys.path.insert(0, PROJECT_ROOT)

from src.satisfaction_analysis.constants import FEATURE_NAMES_12, OUTLIER_SHORTS_IDS
from src.satisfaction_analysis.data_validator import load_and_validate_datasets

NAME_MAP = {
    "comment_rate": "コメント密度",
    "grass_ratio": "草率",
    "question_ratio": "疑問比率",
    "exclamation_ratio": "感嘆符率",
    "sentiment_polarity": "コメント感情極性",
    "comment_vocab_diversity": "語彙多様性(TTR)",
    "comment_semantic_variance": "コメント意味分散",
    "subtitle_sentiment_polarity": "字幕感情極性",
    "speech_rate": "発話速度",
    "sub_comment_similarity": "字幕コメント類似度",
    "segment_length_sec": "動画尺"
}

FEATURE_COLS_11 = [f for f in FEATURE_NAMES_12 if f != 'pause_ratio']


def compute_perm_importance_cv(X, y, clf_fn, n_splits=5, n_repeats=5):
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
    imps = []
    for fold_idx, (tr_idx, val_idx) in enumerate(rskf.split(X, y)):
        clf = clf_fn().fit(X[tr_idx], y[tr_idx])
        res = permutation_importance(
            clf, X[val_idx], y[val_idx],
            n_repeats=20, random_state=42 + fold_idx, scoring='accuracy', n_jobs=1
        )
        imps.append(res.importances_mean)
    mat = np.array(imps)
    return mat.mean(axis=0), mat.std(axis=0)


def main():
    df_survey, df_shorts = load_and_validate_datasets()
    y_23 = (df_survey['Target_Satisfaction'] >= df_survey['Target_Satisfaction'].median()).astype(int).values
    X_23 = df_survey[FEATURE_COLS_11].values

    # 23件での Permutation Importance (安定設定: RF depth=3/leaf=2, DT depth=2/leaf=2)
    rf23_mean, rf23_std = compute_perm_importance_cv(
        X_23, y_23, lambda: RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=2, random_state=42, n_jobs=1)
    )
    dt23_mean, dt23_std = compute_perm_importance_cv(
        X_23, y_23, lambda: DecisionTreeClassifier(max_depth=2, min_samples_leaf=2, random_state=42)
    )

    # 73件は既に exp5 / exp5b で算出済みのものを読み込み
    df_rf73 = pd.read_csv(os.path.join(PROJECT_ROOT, "docs/paper/tables/exp5_rf_permutation_importance_11.csv"))
    df_dt73 = pd.read_csv(os.path.join(PROJECT_ROOT, "docs/paper/tables/exp5b_dt_permutation_importance_11.csv"))

    df_23 = pd.DataFrame({
        'feature': FEATURE_COLS_11,
        'feature_jp': [NAME_MAP[f] for f in FEATURE_COLS_11],
        'rf_23_pi_mean': rf23_mean,
        'rf_23_pi_std': rf23_std,
        'dt_23_pi_mean': dt23_mean,
        'dt_23_pi_std': dt23_std,
    })

    df_merged = df_23.merge(
        df_rf73[['feature', 'perm_imp_mean', 'rank']].rename(columns={'perm_imp_mean': 'rf_73_pi_mean', 'rank': 'rf_73_rank'}),
        on='feature'
    ).merge(
        df_dt73[['feature', 'perm_imp_mean', 'rank']].rename(columns={'perm_imp_mean': 'dt_73_pi_mean', 'rank': 'dt_73_rank'}),
        on='feature'
    )

    df_merged['rf_23_rank'] = df_merged['rf_23_pi_mean'].rank(ascending=False).astype(int)
    df_merged['dt_23_rank'] = df_merged['dt_23_pi_mean'].rank(ascending=False).astype(int)

    df_merged = df_merged.sort_values('rf_23_rank').reset_index(drop=True)
    out_csv = os.path.join(PROJECT_ROOT, "docs/paper/tables/exp5c_rf_dt_perm_importance_23_vs_73.csv")
    df_merged.to_csv(out_csv, index=False)

    print("=== RF & DT Permutation Importance (23件 vs 73件) ===")
    cols = ['feature_jp', 'rf_23_rank', 'rf_23_pi_mean', 'rf_73_rank', 'rf_73_pi_mean', 'dt_23_rank', 'dt_23_pi_mean', 'dt_73_rank', 'dt_73_pi_mean']
    print(df_merged[cols].to_string(index=False))


if __name__ == '__main__':
    main()
