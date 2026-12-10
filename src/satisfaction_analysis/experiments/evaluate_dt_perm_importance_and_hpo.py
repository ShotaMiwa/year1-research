# -*- coding: utf-8 -*-
"""
evaluate_dt_perm_importance_and_hpo.py

実験5-B (DT単独検証):
RFではなく、決定木 (Decision Tree) 単独で Step 1 から全工程を実施し、RF版 (exp5) と比較する。
1. 全11特徴量（pause_ratio除外）を用いたDTの73件内部CVでのPermutation Importance算出
2. DT Permutation Importance上位特徴量の組み合わせ構築（Top-kおよび上位4特徴量間の組み合わせ）
3. 各特徴量セット「それぞれに対して」73件内部CVでDTのハイパーパラメータ最適化を実施
4. 最適化されたDTモデルで73件全量学習 -> 23件アンケートへの完全ブラインド外部転移評価
"""
import os
import sys
import itertools
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'IPAGothic'

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score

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


def optimize_dt_cv(X, y, cv_splits):
    """指定された特徴量セットに対してのみ73件内部CVでDTのHPOを行う"""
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
            preds = clf.predict(X[val_idx])
            scores.append(accuracy_score(y[val_idx], preds))
        mean_sc = float(np.mean(scores))
        if mean_sc > best_score:
            best_score = mean_sc
            best_params = params

    return best_params, best_score


def main():
    t0 = time.time()
    print("=== Loading Datasets ===")
    df_survey, df_shorts = load_and_validate_datasets()
    df_shorts_73 = df_shorts[~df_shorts['shorts_id'].isin(OUTLIER_SHORTS_IDS)].copy().reset_index(drop=True)

    y_survey = (df_survey['Target_Satisfaction'] >= df_survey['Target_Satisfaction'].median()).astype(int).values
    y_shorts = (df_shorts_73['like_rate'] >= df_shorts_73['like_rate'].median()).astype(int).values
    n_survey = len(df_survey)

    X_73_all = df_shorts_73[FEATURE_COLS_11].values
    X_23_all = df_survey[FEATURE_COLS_11].values

    # RF版 (exp5) と完全に同一のCV分割
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    cv_splits = list(rskf.split(X_73_all, y_shorts))

    # ==========================================================================
    # Step 1: 全11特徴量でDTの最適ベースモデルを決定し、Permutation Importanceを算出
    # ==========================================================================
    print("\n" + "=" * 80)
    print("【Step 1】全11特徴量での DT ベースモデル最適化 & Permutation Importance 算出")
    print("=" * 80)

    best_dt_all_params, best_dt_all_cv = optimize_dt_cv(X_73_all, y_shorts, cv_splits)
    print(f"全11特徴量 DT 最適ハイパラ (73件Repeated 5-Fold CV): {best_dt_all_params}, CV精度 = {best_dt_all_cv*100:.2f}%")

    perm_importances_folds = []
    for fold_idx, (tr_idx, val_idx) in enumerate(cv_splits):
        dt_fold = DecisionTreeClassifier(
            max_depth=best_dt_all_params['max_depth'],
            min_samples_leaf=best_dt_all_params['min_samples_leaf'],
            random_state=42
        )
        dt_fold.fit(X_73_all[tr_idx], y_shorts[tr_idx])
        res = permutation_importance(
            dt_fold, X_73_all[val_idx], y_shorts[val_idx],
            n_repeats=20, random_state=42 + fold_idx, scoring='accuracy', n_jobs=1
        )
        perm_importances_folds.append(res.importances_mean)

    perm_matrix = np.array(perm_importances_folds)
    perm_mean = perm_matrix.mean(axis=0)
    perm_std = perm_matrix.std(axis=0)

    df_perm = pd.DataFrame({
        'feature': FEATURE_COLS_11,
        'feature_jp': [NAME_MAP[f] for f in FEATURE_COLS_11],
        'perm_imp_mean': perm_mean,
        'perm_imp_std': perm_std
    }).sort_values('perm_imp_mean', ascending=False).reset_index(drop=True)
    df_perm['rank'] = range(1, len(df_perm) + 1)

    perm_csv = os.path.join(PROJECT_ROOT, "docs/paper/tables/exp5b_dt_permutation_importance_11.csv")
    df_perm.to_csv(perm_csv, index=False)
    print("\n【全11特徴量 DT Permutation Importance ランキング（73件CV検証フォールド平均）】")
    print(df_perm[['rank', 'feature_jp', 'feature', 'perm_imp_mean', 'perm_imp_std']].to_string(index=False))

    # 可視化
    fig, ax = plt.subplots(figsize=(9, 5.5))
    df_plot = df_perm.sort_values('perm_imp_mean', ascending=True)
    colors = ['#ff7f0e' if v > 0 else '#7f7f7f' for v in df_plot['perm_imp_mean']]
    ax.barh(df_plot['feature_jp'], df_plot['perm_imp_mean'], xerr=df_plot['perm_imp_std'],
            color=colors, alpha=0.85, capsize=3)
    ax.axvline(0.0, color='black', linestyle='--', linewidth=1)
    ax.set_title(f"決定木 (DT) Permutation Importance (全11特徴量, 73件Repeated 5-Fold CV検証上)\n[最適DT: {best_dt_all_params}]", fontsize=11)
    ax.set_xlabel("順列重要度 (Accuracy低下量の平均 ± SD)", fontsize=10)
    plt.tight_layout()
    perm_png = os.path.join(PROJECT_ROOT, "docs/paper/figures/exp5b_dt_permutation_importance_11.png")
    perm_pdf = os.path.join(PROJECT_ROOT, "docs/paper/figures/exp5b_dt_permutation_importance_11.pdf")
    plt.savefig(perm_png, dpi=300, bbox_inches='tight')
    plt.savefig(perm_pdf, bbox_inches='tight')
    plt.close()

    # ==========================================================================
    # Step 2: DT Permutation Importance 上位特徴量による組み合わせの構築
    # ==========================================================================
    ranked_feats = df_perm['feature'].tolist()
    top4 = ranked_feats[:4]
    print(f"\nDT上位4特徴量 (Permutation Importance順): {[NAME_MAP[f] for f in top4]}")

    candidate_sets = []
    candidate_sets.append(("ベースライン", "全11特徴量", FEATURE_COLS_11))
    for k in range(1, 6):
        feats = ranked_feats[:k]
        candidate_sets.append(("DT-PI上位累積", f"DT-PI Top-{k} ({'+'.join([NAME_MAP[f] for f in feats])})", feats))

    seen_tuples = {tuple(sorted(s[2])) for s in candidate_sets}
    for r in [2, 3]:
        for comb in itertools.combinations(top4, r):
            if tuple(sorted(comb)) not in seen_tuples:
                seen_tuples.add(tuple(sorted(comb)))
                label = f"DT-PI上位4組合せ({r}変数): {'+'.join([NAME_MAP[f] for f in comb])}"
                candidate_sets.append((f"DT-PI上位4_{r}変数", label, list(comb)))

    # ==========================================================================
    # Step 3 & 4: 各特徴量組み合わせごとに73件CVでDTのHPOを実施し、23件へ外部転移
    # ==========================================================================
    print("\n" + "=" * 80)
    print("【Step 3 & 4】DT単独: 各特徴量セット専用ハイパラ最適化 (73件CV) -> 23件外部転移テスト")
    print("=" * 80)

    rows = []
    for cat, lbl, feats in candidate_sets:
        idx = [FEATURE_COLS_11.index(f) for f in feats]
        X_tr_sub = X_73_all[:, idx]
        X_te_sub = X_23_all[:, idx]

        dt_params, dt_cv = optimize_dt_cv(X_tr_sub, y_shorts, cv_splits)
        dt_clf = DecisionTreeClassifier(
            max_depth=dt_params['max_depth'],
            min_samples_leaf=dt_params['min_samples_leaf'],
            random_state=42
        ).fit(X_tr_sub, y_shorts)
        dt_pred = dt_clf.predict(X_te_sub)
        dt_corr = int(np.sum(dt_pred == y_survey))
        dt_acc = dt_corr / n_survey

        rows.append({
            'category': cat,
            'feature_set': lbl,
            'n_features': len(feats),
            'features_en': '+'.join(feats),
            'dt_best_depth': str(dt_params['max_depth']),
            'dt_best_leaf': dt_params['min_samples_leaf'],
            'dt_73cv_acc': round(dt_cv * 100, 2),
            'dt_transfer_corr': dt_corr,
            'dt_transfer_acc': round(dt_acc * 100, 1),
        })

    df_res = pd.DataFrame(rows)
    res_csv = os.path.join(PROJECT_ROOT, "docs/paper/tables/exp5b_dt_pi_subset_hpo_transfer_results.csv")
    df_res.to_csv(res_csv, index=False)
    print(df_res[['category', 'feature_set', 'dt_best_depth', 'dt_best_leaf', 'dt_73cv_acc', 'dt_transfer_corr', 'dt_transfer_acc']].to_string(index=False))

    # 比較プロット
    fig, ax = plt.subplots(figsize=(11, max(5.5, len(df_res) * 0.45)))
    y_pos = np.arange(len(df_res))
    ax.barh(y_pos, df_res['dt_transfer_acc'], height=0.6, color='#ff7f0e', alpha=0.9, label='決定木 (DT単独PI + セット別HPO)')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_res['feature_set'], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(50.0, color='gray', linestyle=':', linewidth=1, label='チャンスレート (50%)')
    ax.axvline(73.9, color='blue', linestyle='--', linewidth=1, label='線形モデル最高水準 (73.9%)')
    ax.axvline(78.3, color='red', linestyle='-.', linewidth=1, label='コア3変数DT (78.3%)')
    ax.set_xlabel('外部転移的中率 (73件学習 -> 23件テスト, %)', fontsize=10)
    ax.set_title('決定木(DT)単独 Permutation Importance × セット別HPO 外部転移精度', fontsize=12)
    ax.set_xlim(0, 92)
    for i, (_, r) in enumerate(df_res.iterrows()):
        ax.text(r['dt_transfer_acc'] + 1, i, f"{r['dt_transfer_acc']:.1f}% ({r['dt_transfer_corr']}/23, d={r['dt_best_depth']})", va='center', fontsize=8)
    ax.legend(loc='lower right', fontsize=8.5)
    plt.tight_layout()
    vis_png = os.path.join(PROJECT_ROOT, "docs/paper/figures/exp5b_dt_pi_subset_hpo_transfer_comparison.png")
    vis_pdf = os.path.join(PROJECT_ROOT, "docs/paper/figures/exp5b_dt_pi_subset_hpo_transfer_comparison.pdf")
    plt.savefig(vis_png, dpi=300, bbox_inches='tight')
    plt.savefig(vis_pdf, bbox_inches='tight')
    plt.close()

    print(f"\nSaved results to {res_csv}")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == '__main__':
    main()
