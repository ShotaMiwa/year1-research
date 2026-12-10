# -*- coding: utf-8 -*-
"""
run_dt_on_rf_pi_sets_10.py

DTのPIではdepth=1により3〜8位が0.0となり特徴量セット構築が困難だったため、
RFのPIで作成した共通特徴量セット（全10特徴量版）を用いてDTのセット別再HPOおよび23件テストを実行する。
"""
import os
import sys
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'IPAGothic'

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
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


def optimize_dt_cv(X, y, cv_splits):
    param_grid = [
        {'max_depth': d, 'min_samples_leaf': m}
        for d in [1, 2, 3, 4, 5, None]
        for m in [1, 2, 3, 5]
    ]
    best_score = -1.0
    best_params = None
    for params in param_grid:
        scores = []
        for tr_idx, val_idx in cv_splits:
            clf = DecisionTreeClassifier(
                max_depth=params['max_depth'],
                min_samples_leaf=params['min_samples_leaf'],
                random_state=42
            )
            clf.fit(X[tr_idx], y[tr_idx])
            scores.append(accuracy_score(y[val_idx], clf.predict(X[val_idx])))
        mean_sc = float(np.mean(scores))
        if mean_sc > best_score:
            best_score = mean_sc
            best_params = params
    return best_params, best_score


def main():
    df_survey, df_shorts = load_and_validate_datasets()
    df_shorts_73 = df_shorts[~df_shorts['shorts_id'].isin(OUTLIER_SHORTS_IDS)].copy().reset_index(drop=True)
    y_23 = (df_survey['Target_Satisfaction'] >= df_survey['Target_Satisfaction'].median()).astype(int).values
    y_73 = (df_shorts_73['like_rate'] >= df_shorts_73['like_rate'].median()).astype(int).values
    X_73 = df_shorts_73[FEATURE_NAMES_10].values
    X_23 = df_survey[FEATURE_NAMES_10].values

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    cv_splits = list(rskf.split(X_73, y_73))

    # RF-PI (exp6_rf_permutation_importance.csv) のランキングを読み込み
    df_rf_pi = pd.read_csv(os.path.join(PROJECT_ROOT, "docs/paper/tables/exp6_rf_permutation_importance.csv"))
    ranked = df_rf_pi['feature'].tolist()
    top4 = ranked[:4]

    candidates = []
    for k in range(1, 6):
        feats = ranked[:k]
        candidates.append((f"RF-PI上位累積 (Top-{k})", '+'.join([NAME_MAP[f] for f in feats]), feats))
    seen = {tuple(sorted(c[2])) for c in candidates}
    for r in [2, 3]:
        for comb in itertools.combinations(top4, r):
            if tuple(sorted(comb)) not in seen:
                seen.add(tuple(sorted(comb)))
                candidates.append((f"RF上位4組合せ ({r}変数)", '+'.join([NAME_MAP[f] for f in comb]), list(comb)))

    rows = []
    for cat, lbl, feats in candidates:
        idx = [FEATURE_NAMES_10.index(f) for f in feats]
        X_tr_sub = X_73[:, idx]
        X_te_sub = X_23[:, idx]
        p_sub, cv_sub = optimize_dt_cv(X_tr_sub, y_73, cv_splits)
        clf_final = DecisionTreeClassifier(
            max_depth=p_sub['max_depth'],
            min_samples_leaf=p_sub['min_samples_leaf'],
            random_state=42
        ).fit(X_tr_sub, y_73)
        corr_sub = int(np.sum(clf_final.predict(X_te_sub) == y_23))
        acc_sub = corr_sub / len(y_23)
        rows.append({
            'category': cat,
            'feature_set': lbl,
            'n_features': len(feats),
            'best_depth': str(p_sub['max_depth']),
            'best_leaf': p_sub['min_samples_leaf'],
            'cv_73_acc': round(cv_sub * 100, 2),
            'test_23_corr': corr_sub,
            'test_23_acc': round(acc_sub * 100, 1)
        })

    df_final = pd.DataFrame(rows)
    out_csv = os.path.join(PROJECT_ROOT, "docs/paper/tables/exp6_dt_on_rf_sets_transfer_table.csv")
    df_final.to_csv(out_csv, index=False)
    print(df_final[['category', 'feature_set', 'best_depth', 'best_leaf', 'cv_73_acc', 'test_23_corr', 'test_23_acc']].to_string(index=False))

    # グラフ生成
    fig, ax = plt.subplots(figsize=(10, 5.5))
    df_p = df_final.iloc[::-1]
    ax.barh(df_p['feature_set'], df_p['test_23_acc'], color='#ff7f0e', alpha=0.85)
    ax.axvline(50.0, color='gray', linestyle=':', linewidth=1, label='チャンスレート (50%)')
    ax.axvline(52.2, color='blue', linestyle='--', linewidth=1, label='全10特徴量DTデフォルト (52.2%)')
    ax.set_xlim(0, 85)
    for i, (_, r) in enumerate(df_p.iterrows()):
        ax.text(r['test_23_acc'] + 1.0, i, f"{r['test_23_acc']:.1f}% ({r['test_23_corr']}/23)", va='center', fontsize=8.5)
    ax.set_title("決定木 (DT) 共通特徴量セット (RF-PI基準) × セット別HPO → 23件テスト精度", fontsize=11.5)
    ax.set_xlabel("外部転移的中率 (%)", fontsize=10)
    ax.legend(loc='lower right', fontsize=9)
    plt.tight_layout()
    fig_png = os.path.join(PROJECT_ROOT, "docs/paper/figures/exp6_dt_on_rf_sets_transfer.png")
    fig_pdf = os.path.join(PROJECT_ROOT, "docs/paper/figures/exp6_dt_on_rf_sets_transfer.pdf")
    plt.savefig(fig_png, dpi=300, bbox_inches='tight')
    plt.savefig(fig_pdf, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    main()
