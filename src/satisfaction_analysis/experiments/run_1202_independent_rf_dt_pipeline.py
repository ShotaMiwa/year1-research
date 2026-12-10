# -*- coding: utf-8 -*-
"""
run_1202_independent_rf_dt_pipeline.py

設計書 (設計書_20261202_RF_DT独立検証.md) に基づき、
RF と DT を完全に独立したパイプラインとして実行し、表・図表を別々に出力する。
  Step 1: 全11特徴量・デフォルトパラメータでの学習と評価 (73件CV & 23件テスト)
  Step 2: 全11特徴量・ハイパーパラメータ最適化 (HPO)
  Step 3: 最適モデルでの Permutation Importance (PI) 算出
  Step 4: PI結果に基づく特徴量セット候補の作成
  Step 5: 特徴量セットごとの再HPO (73件CV)
  Step 6: 最終モデルの23件テストデータ評価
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
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.inspection import permutation_importance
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

FEATURE_COLS_10 = FEATURE_NAMES_10


def eval_cv_and_test(X_tr, y_tr, X_te, y_te, clf_fn, cv_splits):
    cv_scores = []
    for tr_idx, val_idx in cv_splits:
        c = clf_fn()
        c.fit(X_tr[tr_idx], y_tr[tr_idx])
        cv_scores.append(accuracy_score(y_tr[val_idx], c.predict(X_tr[val_idx])))
    cv_mean = float(np.mean(cv_scores))
    clf_full = clf_fn().fit(X_tr, y_tr)
    preds = clf_full.predict(X_te)
    test_corr = int(np.sum(preds == y_te))
    test_acc = test_corr / len(y_te)
    return cv_mean, test_corr, test_acc


def optimize_hyperparams_cv(X, y, model_type, cv_splits):
    if model_type == 'RF':
        param_grid = [
            {'max_depth': d, 'min_samples_leaf': m}
            for d in [1, 2, 3, 5, None]
            for m in [1, 2, 4]
        ]
    elif model_type == 'DT':
        param_grid = [
            {'max_depth': d, 'min_samples_leaf': m}
            for d in [1, 2, 3, 4, 5, None]
            for m in [1, 2, 3, 5]
        ]
    else:
        raise ValueError(model_type)

    best_score = -1.0
    best_params = None
    for params in param_grid:
        scores = []
        for tr_idx, val_idx in cv_splits:
            if model_type == 'RF':
                clf = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=params['max_depth'],
                    min_samples_leaf=params['min_samples_leaf'],
                    random_state=42,
                    n_jobs=1
                )
            else:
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


def run_pipeline_for_model(model_type, X_73, y_73, X_23, y_23, cv_splits):
    tag = model_type.lower()
    model_jp = "ランダムフォレスト (RF)" if model_type == 'RF' else "決定木 (DT)"
    color = '#2ca02c' if model_type == 'RF' else '#ff7f0e'
    print(f"\n{'='*80}\n【{model_jp} 独立パイプライン開始】\n{'='*80}")

    # Step 1: 全特徴量・デフォルトパラメータ
    if model_type == 'RF':
        def_fn = lambda: RandomForestClassifier(random_state=42, n_jobs=1)
        def_desc = "n_estimators=100, max_depth=None, min_samples_leaf=1 (デフォルト)"
    else:
        def_fn = lambda: DecisionTreeClassifier(random_state=42)
        def_desc = "max_depth=None, min_samples_leaf=1 (デフォルト)"

    def_cv, def_corr, def_acc = eval_cv_and_test(X_73, y_73, X_23, y_23, def_fn, cv_splits)
    print(f"[Step 1] デフォルト全10特徴量: 73件CV = {def_cv*100:.2f}%, 23件テスト = {def_corr}/23 ({def_acc*100:.1f}%)")

    # Step 2: 全特徴量・HPO
    best_all_params, hpo_cv = optimize_hyperparams_cv(X_73, y_73, model_type, cv_splits)
    if model_type == 'RF':
        hpo_fn = lambda: RandomForestClassifier(
            n_estimators=100, max_depth=best_all_params['max_depth'],
            min_samples_leaf=best_all_params['min_samples_leaf'], random_state=42, n_jobs=1
        )
    else:
        hpo_fn = lambda: DecisionTreeClassifier(
            max_depth=best_all_params['max_depth'],
            min_samples_leaf=best_all_params['min_samples_leaf'], random_state=42
        )
    _, hpo_corr, hpo_acc = eval_cv_and_test(X_73, y_73, X_23, y_23, hpo_fn, cv_splits)
    hpo_desc = f"max_depth={best_all_params['max_depth']}, min_samples_leaf={best_all_params['min_samples_leaf']}"
    print(f"[Step 2] HPO後全10特徴量 ({hpo_desc}): 73件CV = {hpo_cv*100:.2f}%, 23件テスト = {hpo_corr}/23 ({hpo_acc*100:.1f}%)")

    df_s12 = pd.DataFrame([
        {'step': 'Step 1: 全10特徴量 (デフォルト)', 'params': def_desc, 'cv_73_acc': round(def_cv*100, 2), 'test_23_corr': def_corr, 'test_23_acc': round(def_acc*100, 1)},
        {'step': 'Step 2: 全10特徴量 (HPO後)', 'params': hpo_desc, 'cv_73_acc': round(hpo_cv*100, 2), 'test_23_corr': hpo_corr, 'test_23_acc': round(hpo_acc*100, 1)},
    ])
    df_s12.to_csv(os.path.join(PROJECT_ROOT, f"docs/paper/tables/exp6_{tag}_step1_step2_summary.csv"), index=False)

    # Step 3: 最適モデルによる Permutation Importance
    perm_folds = []
    for fold_idx, (tr_idx, val_idx) in enumerate(cv_splits):
        clf = hpo_fn().fit(X_73[tr_idx], y_73[tr_idx])
        res = permutation_importance(clf, X_73[val_idx], y_73[val_idx], n_repeats=20, random_state=42+fold_idx, scoring='accuracy', n_jobs=1)
        perm_folds.append(res.importances_mean)
    perm_mat = np.array(perm_folds)
    df_pi = pd.DataFrame({
        'feature': FEATURE_COLS_10,
        'feature_jp': [NAME_MAP[f] for f in FEATURE_COLS_10],
        'perm_imp_mean': perm_mat.mean(axis=0),
        'perm_imp_std': perm_mat.std(axis=0)
    }).sort_values('perm_imp_mean', ascending=False).reset_index(drop=True)
    df_pi['rank'] = range(1, len(df_pi) + 1)
    df_pi.to_csv(os.path.join(PROJECT_ROOT, f"docs/paper/tables/exp6_{tag}_permutation_importance.csv"), index=False)
    print(f"\n[Step 3] {model_jp} Permutation Importance 上位5:")
    print(df_pi[['rank', 'feature_jp', 'perm_imp_mean', 'perm_imp_std']].head(5).to_string(index=False))

    # Step 4: 特徴量セット候補の作成
    ranked = df_pi['feature'].tolist()
    top4 = ranked[:4]
    candidates = []
    for k in range(1, 6):
        feats = ranked[:k]
        candidates.append((f"PI上位累積 (Top-{k})", '+'.join([NAME_MAP[f] for f in feats]), feats))
    seen = {tuple(sorted(c[2])) for c in candidates}
    for r in [2, 3]:
        for comb in itertools.combinations(top4, r):
            if tuple(sorted(comb)) not in seen:
                seen.add(tuple(sorted(comb)))
                candidates.append((f"上位4特徴量組合せ ({r}変数)", '+'.join([NAME_MAP[f] for f in comb]), list(comb)))

    # Step 5 & 6: セット別再HPO -> 23件最終テスト
    final_rows = []
    for cat, lbl, feats in candidates:
        idx = [FEATURE_COLS_10.index(f) for f in feats]
        X_tr_sub = X_73[:, idx]
        X_te_sub = X_23[:, idx]
        p_sub, cv_sub = optimize_hyperparams_cv(X_tr_sub, y_73, model_type, cv_splits)
        if model_type == 'RF':
            sub_fn = lambda: RandomForestClassifier(
                n_estimators=100, max_depth=p_sub['max_depth'],
                min_samples_leaf=p_sub['min_samples_leaf'], random_state=42, n_jobs=1
            )
        else:
            sub_fn = lambda: DecisionTreeClassifier(
                max_depth=p_sub['max_depth'],
                min_samples_leaf=p_sub['min_samples_leaf'], random_state=42
            )
        clf_final = sub_fn().fit(X_tr_sub, y_73)
        corr_sub = int(np.sum(clf_final.predict(X_te_sub) == y_23))
        acc_sub = corr_sub / len(y_23)
        final_rows.append({
            'category': cat,
            'feature_set': lbl,
            'n_features': len(feats),
            'best_depth': str(p_sub['max_depth']),
            'best_leaf': p_sub['min_samples_leaf'],
            'cv_73_acc': round(cv_sub * 100, 2),
            'test_23_corr': corr_sub,
            'test_23_acc': round(acc_sub * 100, 1)
        })

    df_final = pd.DataFrame(final_rows)
    df_final.to_csv(os.path.join(PROJECT_ROOT, f"docs/paper/tables/exp6_{tag}_final_transfer_table.csv"), index=False)
    print(f"\n[Step 5 & 6] {model_jp} 最終テスト評価表:")
    print(df_final[['category', 'feature_set', 'best_depth', 'best_leaf', 'cv_73_acc', 'test_23_corr', 'test_23_acc']].to_string(index=False))

    # 2パネル図生成 (左: PI, 右: セット別転移精度)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    df_pi_p = df_pi.sort_values('perm_imp_mean', ascending=True)
    c_bars = [color if v > 0 else '#7f7f7f' for v in df_pi_p['perm_imp_mean']]
    axes[0].barh(df_pi_p['feature_jp'], df_pi_p['perm_imp_mean'], xerr=df_pi_p['perm_imp_std'], color=c_bars, alpha=0.85, capsize=3)
    axes[0].axvline(0.0, color='black', linestyle='--', linewidth=1)
    axes[0].set_title(f"{model_jp} Permutation Importance\n(全10特徴量 HPO済: {hpo_desc})", fontsize=11)
    axes[0].set_xlabel("順列重要度 (Accuracy低下量 ± SD)", fontsize=9.5)

    df_f_p = df_final.iloc[::-1]
    axes[1].barh(df_f_p['feature_set'], df_f_p['test_23_acc'], color=color, alpha=0.85)
    axes[1].axvline(50.0, color='gray', linestyle=':', linewidth=1, label='チャンスレート (50%)')
    axes[1].axvline(round(hpo_acc*100, 1), color='blue', linestyle='--', linewidth=1, label=f'全10特徴量HPO後 ({hpo_acc*100:.1f}%)')
    axes[1].set_xlim(0, 88)
    for i, (_, r) in enumerate(df_f_p.iterrows()):
        axes[1].text(r['test_23_acc'] + 1.0, i, f"{r['test_23_acc']:.1f}% ({r['test_23_corr']}/23)", va='center', fontsize=8)
    axes[1].set_title(f"{model_jp} 特徴量セット別HPO → 23件テスト精度", fontsize=11)
    axes[1].set_xlabel("外部転移的中率 (%)", fontsize=9.5)
    axes[1].legend(loc='lower right', fontsize=8.5)

    plt.tight_layout()
    fig_png = os.path.join(PROJECT_ROOT, f"docs/paper/figures/exp6_{tag}_pi_and_transfer.png")
    fig_pdf = os.path.join(PROJECT_ROOT, f"docs/paper/figures/exp6_{tag}_pi_and_transfer.pdf")
    plt.savefig(fig_png, dpi=300, bbox_inches='tight')
    plt.savefig(fig_pdf, bbox_inches='tight')
    plt.close()


def main():
    t0 = time.time()
    df_survey, df_shorts = load_and_validate_datasets()
    df_shorts_73 = df_shorts[~df_shorts['shorts_id'].isin(OUTLIER_SHORTS_IDS)].copy().reset_index(drop=True)
    y_23 = (df_survey['Target_Satisfaction'] >= df_survey['Target_Satisfaction'].median()).astype(int).values
    y_73 = (df_shorts_73['like_rate'] >= df_shorts_73['like_rate'].median()).astype(int).values
    X_73 = df_shorts_73[FEATURE_COLS_10].values
    X_23 = df_survey[FEATURE_COLS_10].values

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    cv_splits = list(rskf.split(X_73, y_73))

    run_pipeline_for_model('RF', X_73, y_73, X_23, y_23, cv_splits)
    run_pipeline_for_model('DT', X_73, y_73, X_23, y_23, cv_splits)
    print(f"\nAll done in {time.time() - t0:.1f}s")


if __name__ == '__main__':
    main()
