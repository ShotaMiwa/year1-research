# -*- coding: utf-8 -*-
"""
evaluate_linear_models_10_features.py

厳選10特徴量 (FEATURE_NAMES_10: pause_ratio と comment_vocab_diversity を除外) における
Linear SVM / ロジスティック回帰のパイプライン再検証スクリプト。
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

PROJECT_ROOT = "/home/shota/work/year1"
sys.path.insert(0, PROJECT_ROOT)

from src.satisfaction_analysis.constants import FEATURE_NAMES_10, OUTLIER_SHORTS_IDS
from src.satisfaction_analysis.data_validator import load_and_validate_datasets

NAME_MAP = {
    "comment_rate": "コメント密度",
    "grass_ratio": "草率",
    "question_ratio": "疑問比率",
    "exclamation_ratio": "感嘆符率",
    "sentiment_polarity": "コメント感情極性",
    "comment_semantic_variance": "コメント意味分散",
    "subtitle_sentiment_polarity": "字幕感情極性",
    "speech_rate": "発話速度",
    "sub_comment_similarity": "字幕コメント類似度",
    "segment_length_sec": "動画尺"
}


def run_rfe_survey_nested(X_23_z, y_23, clf_fn):
    n = len(y_23)
    outer_preds = []
    k_log = []
    freq = {f: 0 for f in FEATURE_NAMES_10}
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        X_in, y_in = X_23_z[tr], y_23[tr]
        current = list(range(len(FEATURE_NAMES_10)))
        history = []
        while len(current) >= 1:
            k = len(current)
            in_preds = []
            for m in range(len(tr)):
                m_tr = [p for p in range(len(tr)) if p != m]
                c = clf_fn().fit(X_in[m_tr][:, current], y_in[m_tr])
                in_preds.append(c.predict(X_in[[m]][:, current])[0])
            history.append((k, list(current), float(np.mean(in_preds == y_in))))
            if k == 1:
                break
            c_full = clf_fn().fit(X_in[:, current], y_in)
            worst = int(np.argmin(np.abs(c_full.coef_[0])))
            current.pop(worst)
        best_k, best_feats, _ = max(history, key=lambda x: (x[2], -x[0]))
        k_log.append(best_k)
        for idx in best_feats:
            freq[FEATURE_NAMES_10[idx]] += 1
        c_out = clf_fn().fit(X_in[:, best_feats], y_in)
        outer_preds.append(c_out.predict(X_23_z[[i]][:, best_feats])[0])
    corr = int(np.sum(outer_preds == y_23))
    return corr, corr / n, float(np.mean(k_log)), freq


def run_rfe_73_transfer(X_73_z, y_73, X_23_z, y_23, clf_fn):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    current = list(range(len(FEATURE_NAMES_10)))
    history = []
    while len(current) >= 1:
        k = len(current)
        scores = []
        for tr, val in cv.split(X_73_z, y_73):
            c = clf_fn().fit(X_73_z[tr][:, current], y_73[tr])
            scores.append(accuracy_score(y_73[val], c.predict(X_73_z[val][:, current])))
        history.append((k, list(current), float(np.mean(scores))))
        if k == 1:
            break
        c_full = clf_fn().fit(X_73_z[:, current], y_73)
        worst = int(np.argmin(np.abs(c_full.coef_[0])))
        current.pop(worst)
    best_k, best_feats, best_cv = max(history, key=lambda x: (x[2], -x[0]))
    c_tr = clf_fn().fit(X_73_z[:, best_feats], y_73)
    corr = int(np.sum(c_tr.predict(X_23_z[:, best_feats]) == y_23))
    return best_k, best_cv, corr, corr / len(y_23), [FEATURE_NAMES_10[i] for i in best_feats]


def main():
    df_survey, df_shorts = load_and_validate_datasets()
    df_shorts_73 = df_shorts[~df_shorts['shorts_id'].isin(OUTLIER_SHORTS_IDS)].copy().reset_index(drop=True)
    y_23 = (df_survey['Target_Satisfaction'] >= df_survey['Target_Satisfaction'].median()).astype(int).values
    y_73 = (df_shorts_73['like_rate'] >= df_shorts_73['like_rate'].median()).astype(int).values

    X_73_z = StandardScaler().fit_transform(df_shorts_73[FEATURE_NAMES_10].values)
    X_23_z = StandardScaler().fit_transform(df_survey[FEATURE_NAMES_10].values)

    svm_fn = lambda: SVC(kernel='linear', C=1.0, random_state=42)
    lr_fn = lambda: LogisticRegression(C=1.0, random_state=42, max_iter=1000)

    # 1. 初期10特徴量重み & 全10特徴量転移
    svm_all = svm_fn().fit(X_73_z, y_73)
    lr_all = lr_fn().fit(X_73_z, y_73)

    df_w = pd.DataFrame({
        'feature': FEATURE_NAMES_10,
        'feature_jp': [NAME_MAP[f] for f in FEATURE_NAMES_10],
        'svm_weight_abs': np.abs(svm_all.coef_[0]),
        'lr_weight_abs': np.abs(lr_all.coef_[0])
    }).sort_values('svm_weight_abs', ascending=False).reset_index(drop=True)
    df_w['rank'] = range(1, len(df_w) + 1)
    df_w.to_csv(os.path.join(PROJECT_ROOT, "docs/paper/tables/exp6_linear_10feat_weights.csv"), index=False)
    print("=== 1. 全10特徴量 重み絶対値ランキング (73件) ===")
    print(df_w[['rank', 'feature_jp', 'svm_weight_abs', 'lr_weight_abs']].to_string(index=False))

    svm_all_corr = int(np.sum(svm_all.predict(X_23_z) == y_23))
    lr_all_corr = int(np.sum(lr_all.predict(X_23_z) == y_23))
    print(f"\n=== 2. 全10特徴量 外部転移 ===")
    print(f"Linear SVM: {svm_all_corr}/23 ({svm_all_corr/23*100:.1f}%)")
    print(f"Logistic Regression: {lr_all_corr}/23 ({lr_all_corr/23*100:.1f}%)")

    # 2. Nested RFE & 73件RFE転移
    svm_n_corr, svm_n_acc, svm_n_k, svm_freq = run_rfe_survey_nested(X_23_z, y_23, svm_fn)
    lr_n_corr, lr_n_acc, lr_n_k, lr_freq = run_rfe_survey_nested(X_23_z, y_23, lr_fn)

    svm_73_k, svm_73_cv, svm_73_corr, svm_73_acc, svm_73_feats = run_rfe_73_transfer(X_73_z, y_73, X_23_z, y_23, svm_fn)
    lr_73_k, lr_73_cv, lr_73_corr, lr_73_acc, lr_73_feats = run_rfe_73_transfer(X_73_z, y_73, X_23_z, y_23, lr_fn)

    df_sum = pd.DataFrame([
        {
            'model': 'Linear SVM',
            'all10_transfer': f"{svm_all_corr}/23 ({svm_all_corr/23*100:.1f}%)",
            'nested_rfe_23': f"{svm_n_corr}/23 ({svm_n_acc*100:.1f}%)",
            'nested_avg_k': round(svm_n_k, 1),
            'rfe73_k': svm_73_k,
            'rfe73_cv': f"{svm_73_cv*100:.1f}%",
            'rfe73_transfer': f"{svm_73_corr}/23 ({svm_73_acc*100:.1f}%)",
            'rfe73_feats': '+'.join([NAME_MAP[f] for f in svm_73_feats])
        },
        {
            'model': 'Logistic Regression',
            'all10_transfer': f"{lr_all_corr}/23 ({lr_all_corr/23*100:.1f}%)",
            'nested_rfe_23': f"{lr_n_corr}/23 ({lr_n_acc*100:.1f}%)",
            'nested_avg_k': round(lr_n_k, 1),
            'rfe73_k': lr_73_k,
            'rfe73_cv': f"{lr_73_cv*100:.1f}%",
            'rfe73_transfer': f"{lr_73_corr}/23 ({lr_73_acc*100:.1f}%)",
            'rfe73_feats': '+'.join([NAME_MAP[f] for f in lr_73_feats])
        }
    ])
    df_sum.to_csv(os.path.join(PROJECT_ROOT, "docs/paper/tables/exp6_linear_10feat_summary.csv"), index=False)
    print("\n=== 3. 線形モデル 10特徴量 RFE サマリー ===")
    print(df_sum.to_string(index=False))


if __name__ == '__main__':
    main()
