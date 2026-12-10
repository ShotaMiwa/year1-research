# -*- coding: utf-8 -*-
"""
evaluate_rf_perm_importance_and_hpo.py

実験5:
1. 全11特徴量（pause_ratio除外）を用いたRandom Forestの73件内部CVでのPermutation Importance算出
2. Permutation Importance上位特徴量の組み合わせ構築（Top-kおよび上位特徴量間の組み合わせ）
3. 各特徴量セット「それぞれに対して」73件内部CVでハイパーパラメータ最適化（DT / RF）を実施
4. 最適化されたモデルで73件全量学習 -> 23件アンケートへの完全ブラインド外部転移評価
（比較対照として、従来のコア3変数組み合わせに対しても特徴量セット別のHPOを再実施）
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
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


def optimize_hyperparams_cv(X, y, model_type, cv_splits):
    """指定された特徴量セットに対してのみ73件内部CVでHPOを行う"""
    if model_type == 'DT':
        param_grid = [
            {'max_depth': d, 'min_samples_leaf': m}
            for d in [1, 2, 3, 4, 5, None]
            for m in [1, 2, 3, 5]
        ]
    elif model_type == 'RF':
        param_grid = [
            {'max_depth': d, 'min_samples_leaf': m}
            for d in [1, 2, 3, 5, None]
            for m in [1, 2, 4]
        ]
    else:
        raise ValueError(model_type)

    best_score = -1.0
    best_params = None

    for params in param_grid:
        # depth=1 で min_samples_leaf>1 も許容されるが冗長チェックはそのまま許容
        scores = []
        for tr_idx, val_idx in cv_splits:
            if model_type == 'DT':
                clf = DecisionTreeClassifier(
                    max_depth=params['max_depth'],
                    min_samples_leaf=params['min_samples_leaf'],
                    random_state=42
                )
            else:
                clf = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=params['max_depth'],
                    min_samples_leaf=params['min_samples_leaf'],
                    random_state=42,
                    n_jobs=1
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

    # 反復5分割CV (5分割 x 5回反復 = 25フォールド) で安定評価
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    cv_splits = list(rskf.split(X_73_all, y_shorts))

    # ==========================================================================
    # Step 1: 全11特徴量でRFの最適ベースモデルを決定し、Permutation Importanceを算出
    # ==========================================================================
    print("\n" + "=" * 80)
    print("【Step 1】全11特徴量での RF ベースモデル最適化 & Permutation Importance 算出")
    print("=" * 80)

    best_rf_all_params, best_rf_all_cv = optimize_hyperparams_cv(X_73_all, y_shorts, 'RF', cv_splits)
    print(f"全11特徴量 RF 最適ハイパラ (73件Repeated 5-Fold CV): {best_rf_all_params}, CV精度 = {best_rf_all_cv*100:.2f}%")

    # 各検証フォールド上でPermutation Importanceを計算し、25フォールド平均をとる（過学習を排除）
    perm_importances_folds = []
    for fold_idx, (tr_idx, val_idx) in enumerate(cv_splits):
        rf_fold = RandomForestClassifier(
            n_estimators=100,
            max_depth=best_rf_all_params['max_depth'],
            min_samples_leaf=best_rf_all_params['min_samples_leaf'],
            random_state=42,
            n_jobs=1
        )
        rf_fold.fit(X_73_all[tr_idx], y_shorts[tr_idx])
        res = permutation_importance(
            rf_fold, X_73_all[val_idx], y_shorts[val_idx],
            n_repeats=20, random_state=42 + fold_idx, scoring='accuracy', n_jobs=1
        )
        perm_importances_folds.append(res.importances_mean)

    perm_matrix = np.array(perm_importances_folds)  # shape: (25, 11)
    perm_mean = perm_matrix.mean(axis=0)
    perm_std = perm_matrix.std(axis=0)

    df_perm = pd.DataFrame({
        'feature': FEATURE_COLS_11,
        'feature_jp': [NAME_MAP[f] for f in FEATURE_COLS_11],
        'perm_imp_mean': perm_mean,
        'perm_imp_std': perm_std
    }).sort_values('perm_imp_mean', ascending=False).reset_index(drop=True)
    df_perm['rank'] = range(1, len(df_perm) + 1)

    perm_csv = os.path.join(PROJECT_ROOT, "docs/paper/tables/exp5_rf_permutation_importance_11.csv")
    df_perm.to_csv(perm_csv, index=False)
    print("\n【全11特徴量 RF Permutation Importance ランキング（73件CV検証フォールド平均）】")
    print(df_perm[['rank', 'feature_jp', 'feature', 'perm_imp_mean', 'perm_imp_std']].to_string(index=False))

    # 可視化
    fig, ax = plt.subplots(figsize=(9, 5.5))
    df_plot = df_perm.sort_values('perm_imp_mean', ascending=True)
    colors = ['#2ca02c' if v > 0 else '#7f7f7f' for v in df_plot['perm_imp_mean']]
    ax.barh(df_plot['feature_jp'], df_plot['perm_imp_mean'], xerr=df_plot['perm_imp_std'],
            color=colors, alpha=0.85, capsize=3)
    ax.axvline(0.0, color='black', linestyle='--', linewidth=1)
    ax.set_title(f"RF Permutation Importance (全11特徴量, 73件Repeated 5-Fold CV検証上)\n[最適RF: {best_rf_all_params}]", fontsize=11)
    ax.set_xlabel("順列重要度 (Accuracy低下量の平均 ± SD)", fontsize=10)
    plt.tight_layout()
    perm_png = os.path.join(PROJECT_ROOT, "docs/paper/figures/exp5_rf_permutation_importance_11.png")
    perm_pdf = os.path.join(PROJECT_ROOT, "docs/paper/figures/exp5_rf_permutation_importance_11.pdf")
    plt.savefig(perm_png, dpi=300, bbox_inches='tight')
    plt.savefig(perm_pdf, bbox_inches='tight')
    plt.close()

    # ==========================================================================
    # Step 2: Permutation Importance 上位特徴量による組み合わせの構築
    # ==========================================================================
    ranked_feats = df_perm['feature'].tolist()
    top4 = ranked_feats[:4]
    print(f"\n上位4特徴量 (Permutation Importance順): {[NAME_MAP[f] for f in top4]}")

    candidate_sets = []
    # 0. 全11特徴量ベースライン
    candidate_sets.append(("ベースライン", "全11特徴量", FEATURE_COLS_11))
    # 1. 上位からの累積セット (Top-1 ~ Top-5)
    for k in range(1, 6):
        feats = ranked_feats[:k]
        candidate_sets.append(("PI上位累積", f"PI Top-{k} ({'+'.join([NAME_MAP[f] for f in feats])})", feats))

    # 2. PI上位4特徴量から作る全2変数・3変数組み合わせ (既に累積に含まれるものは重複回避可だが明示的に記録)
    seen_tuples = {tuple(sorted(s[2])) for s in candidate_sets}
    for r in [2, 3]:
        for comb in itertools.combinations(top4, r):
            if tuple(sorted(comb)) not in seen_tuples:
                seen_tuples.add(tuple(sorted(comb)))
                label = f"PI上位4組合せ({r}変数): {'+'.join([NAME_MAP[f] for f in comb])}"
                candidate_sets.append((f"PI上位4_{r}変数", label, list(comb)))

    # 3. 従来の安定コア3変数（アンケート側RFE由来）の組に対しても「特徴量セットごとのHPO」を実施して比較
    legacy_core = [
        ("従来コア比較", "疑問比率単体", ['question_ratio']),
        ("従来コア比較", "動画尺単体", ['segment_length_sec']),
        ("従来コア比較", "コメント意味分散単体", ['comment_semantic_variance']),
        ("従来コア比較", "疑問比率+動画尺", ['question_ratio', 'segment_length_sec']),
        ("従来コア比較", "動画尺+コメント意味分散", ['segment_length_sec', 'comment_semantic_variance']),
        ("従来コア比較", "疑問比率+コメント意味分散", ['question_ratio', 'comment_semantic_variance']),
        ("従来コア比較", "疑問比率+動画尺+コメント意味分散", ['question_ratio', 'segment_length_sec', 'comment_semantic_variance']),
    ]
    for cat, lbl, feats in legacy_core:
        if tuple(sorted(feats)) not in seen_tuples:
            candidate_sets.append((cat, lbl, feats))
        else:
            # 既にPIセットに含まれている場合はラベル注記用にそのまま確認可能
            candidate_sets.append((cat + "(PI重複)", lbl, feats))

    # ==========================================================================
    # Step 3 & 4: 各特徴量組み合わせごとに73件CVでHPOを実施し、23件へ外部転移
    # ==========================================================================
    print("\n" + "=" * 80)
    print("【Step 3 & 4】各特徴量セット専用ハイパラ最適化 (73件CV) -> 23件外部転移テスト")
    print("=" * 80)

    rows = []
    for cat, lbl, feats in candidate_sets:
        idx = [FEATURE_COLS_11.index(f) for f in feats]
        X_tr_sub = X_73_all[:, idx]
        X_te_sub = X_23_all[:, idx]

        # 決定木 HPO
        dt_params, dt_cv = optimize_hyperparams_cv(X_tr_sub, y_shorts, 'DT', cv_splits)
        dt_clf = DecisionTreeClassifier(
            max_depth=dt_params['max_depth'],
            min_samples_leaf=dt_params['min_samples_leaf'],
            random_state=42
        ).fit(X_tr_sub, y_shorts)
        dt_pred = dt_clf.predict(X_te_sub)
        dt_corr = int(np.sum(dt_pred == y_survey))
        dt_acc = dt_corr / n_survey

        # RF HPO
        rf_params, rf_cv = optimize_hyperparams_cv(X_tr_sub, y_shorts, 'RF', cv_splits)
        rf_clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=rf_params['max_depth'],
            min_samples_leaf=rf_params['min_samples_leaf'],
            random_state=42,
            n_jobs=1
        ).fit(X_tr_sub, y_shorts)
        rf_pred = rf_clf.predict(X_te_sub)
        rf_corr = int(np.sum(rf_pred == y_survey))
        rf_acc = rf_corr / n_survey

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
            'rf_best_depth': str(rf_params['max_depth']),
            'rf_best_leaf': rf_params['min_samples_leaf'],
            'rf_73cv_acc': round(rf_cv * 100, 2),
            'rf_transfer_corr': rf_corr,
            'rf_transfer_acc': round(rf_acc * 100, 1),
        })

    df_res = pd.DataFrame(rows)
    res_csv = os.path.join(PROJECT_ROOT, "docs/paper/tables/exp5_pi_subset_hpo_transfer_results.csv")
    df_res.to_csv(res_csv, index=False)

    # コンソールへ見やすく出力
    disp_cols = [
        'category', 'feature_set', 'dt_best_depth', 'dt_best_leaf', 'dt_73cv_acc',
        'dt_transfer_corr', 'dt_transfer_acc', 'rf_best_depth', 'rf_best_leaf',
        'rf_73cv_acc', 'rf_transfer_corr', 'rf_transfer_acc'
    ]
    print(df_res[disp_cols].to_string(index=False))

    # 比較プロット（PI上位セット中心 + 最高精度ハイライト）
    df_vis = df_res[~df_res['category'].str.contains('重複')].copy()
    fig, ax = plt.subplots(figsize=(12, max(6, len(df_vis) * 0.45)))
    y_pos = np.arange(len(df_vis))
    h = 0.38
    ax.barh(y_pos + h/2, df_vis['dt_transfer_acc'], height=h, label='決定木 (セット別HPO済)', color='#ff7f0e', alpha=0.9)
    ax.barh(y_pos - h/2, df_vis['rf_transfer_acc'], height=h, label='ランダムフォレスト (セット別HPO済)', color='#2ca02c', alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_vis['feature_set'], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(50.0, color='gray', linestyle=':', linewidth=1, label='チャンスレート (50%)')
    ax.axvline(73.9, color='blue', linestyle='--', linewidth=1, label='線形モデル最高水準 (73.9%)')
    ax.set_xlabel('外部転移的中率 (73件学習 -> 23件テスト, %)', fontsize=10)
    ax.set_title('Permutation Importanceベース特徴量組み合わせ × セット別HPO 外部転移精度比較', fontsize=12)
    ax.set_xlim(0, 95)
    for i, (_, r) in enumerate(df_vis.iterrows()):
        ax.text(r['dt_transfer_acc'] + 1, i + h/2, f"{r['dt_transfer_acc']:.1f}% (d={r['dt_best_depth']})", va='center', fontsize=8)
        ax.text(r['rf_transfer_acc'] + 1, i - h/2, f"{r['rf_transfer_acc']:.1f}% (d={r['rf_best_depth']})", va='center', fontsize=8)
    ax.legend(loc='lower right', fontsize=9)
    plt.tight_layout()
    vis_png = os.path.join(PROJECT_ROOT, "docs/paper/figures/exp5_pi_subset_hpo_transfer_comparison.png")
    vis_pdf = os.path.join(PROJECT_ROOT, "docs/paper/figures/exp5_pi_subset_hpo_transfer_comparison.pdf")
    plt.savefig(vis_png, dpi=300, bbox_inches='tight')
    plt.savefig(vis_pdf, bbox_inches='tight')
    plt.close()

    print(f"\nSaved results to {res_csv}")
    print(f"Saved figures to {perm_png} and {vis_png}")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == '__main__':
    main()
