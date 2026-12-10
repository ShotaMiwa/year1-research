# -*- coding: utf-8 -*-
"""
evaluate_tree_rf_missing_analyses.py
SVM/ロジスティック回帰で実施されていたが決定木/RFで未実施・未資料化だった分析を完全補完するスクリプト

1. 73件データにおける決定木・RFの初期11特徴量重要度（Gini重要度）の集計・保存・可視化
2. 73件データ内部CVによるRFE実行と、自律選抜特徴量による外部転移精度の検証（完全自動転移の横並び比較）
3. 23件データにおけるSFS（前進貪欲選択）結果の集計と局所解トラップの検証
4. 決定木（depth=2）最高精度78.3%における「誤分類5件」の境界値・事例分析（ルール抽出）
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'IPAGothic'

from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

PROJECT_ROOT = "/home/shota/work/year1"
sys.path.insert(0, PROJECT_ROOT)

from src.satisfaction_analysis.constants import FEATURE_NAMES_12, OUTLIER_SHORTS_IDS
from src.satisfaction_analysis.data_validator import load_and_validate_datasets

name_map = {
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

def main():
    print("=== Loading Datasets ===")
    df_survey, df_shorts = load_and_validate_datasets()
    df_shorts_73 = df_shorts[~df_shorts['shorts_id'].isin(OUTLIER_SHORTS_IDS)].copy().reset_index(drop=True)

    y_survey = (df_survey['Target_Satisfaction'] >= df_survey['Target_Satisfaction'].median()).astype(int).values
    y_shorts = (df_shorts_73['like_rate'] >= df_shorts_73['like_rate'].median()).astype(int).values
    n_survey = len(df_survey)

    X_73 = df_shorts_73[FEATURE_COLS_11].values
    X_23 = df_survey[FEATURE_COLS_11].values

    # ----------------------------------------------------
    # 1. 73件データにおける初期11特徴量重要度
    # ----------------------------------------------------
    print("\n--- 1. 初期11特徴量重要度の算出 ---")
    dt1 = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X_73, y_shorts)
    dt2 = DecisionTreeClassifier(max_depth=2, min_samples_leaf=2, random_state=42).fit(X_73, y_shorts)
    rf5 = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=2, random_state=42).fit(X_73, y_shorts)
    rf3 = RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=2, random_state=42).fit(X_73, y_shorts)

    df_imp = pd.DataFrame({
        'feature': FEATURE_COLS_11,
        'feature_jp': [name_map[f] for f in FEATURE_COLS_11],
        'dt1_importance': dt1.feature_importances_,
        'dt2_importance': dt2.feature_importances_,
        'rf5_importance': rf5.feature_importances_,
        'rf3_importance': rf3.feature_importances_
    }).sort_values('rf5_importance', ascending=False).reset_index(drop=True)
    df_imp['rank'] = range(1, len(df_imp) + 1)

    table_path = os.path.join(PROJECT_ROOT, "docs/paper/tables/exp4_tree_rf_initial_feature_weights_11.csv")
    df_imp.to_csv(table_path, index=False)
    print(f"Saved initial feature weights to {table_path}")
    print(df_imp[['rank', 'feature_jp', 'feature', 'dt1_importance', 'dt2_importance', 'rf5_importance']])

    # グラフ描画（論文用PDF & PNG）
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    df_plot_rf = df_imp.sort_values('rf5_importance', ascending=True)
    axes[0].barh(df_plot_rf['feature_jp'], df_plot_rf['rf5_importance'], color='#2ca02c')
    axes[0].set_title("Random Forest (depth=5) 初期重要度 (73件データ)", fontsize=12)
    axes[0].set_xlabel("Gini重要度 (feature_importances_)")

    df_plot_dt = df_imp.sort_values('dt2_importance', ascending=True)
    axes[1].barh(df_plot_dt['feature_jp'], df_plot_dt['dt2_importance'], color='#ff7f0e')
    axes[1].set_title("決定木 (depth=2) 初期重要度 (73件データ)", fontsize=12)
    axes[1].set_xlabel("Gini重要度 (feature_importances_)")

    plt.tight_layout()
    fig_pdf = os.path.join(PROJECT_ROOT, "docs/paper/figures/exp4_tree_rf_feature_weights_ranking_11.pdf")
    fig_png = os.path.join(PROJECT_ROOT, "docs/paper/figures/exp4_tree_rf_feature_weights_ranking_11.png")
    plt.savefig(fig_pdf, bbox_inches='tight')
    plt.savefig(fig_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved figures to {fig_png} and {fig_pdf}")

    # ----------------------------------------------------
    # 2. 73件データ内部でのRFE実行 & 外部転移精度
    # ----------------------------------------------------
    print("\n--- 2. 73件データ内部CVによるRFE自律選抜 & 外部転移 ---")
    cv73 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def run_73_rfe(clf_fn):
        current = list(range(len(FEATURE_COLS_11)))
        history = []
        while len(current) >= 1:
            k = len(current)
            cv_scores = []
            for tr_idx, val_idx in cv73.split(X_73, y_shorts):
                c = clf_fn()
                c.fit(X_73[tr_idx][:, current], y_shorts[tr_idx])
                preds = c.predict(X_73[val_idx][:, current])
                cv_scores.append(accuracy_score(y_shorts[val_idx], preds))
            mean_cv = np.mean(cv_scores)
            history.append((k, list(current), mean_cv))
            if k == 1:
                break
            full_c = clf_fn().fit(X_73[:, current], y_shorts)
            worst = np.argmin(full_c.feature_importances_)
            current.pop(worst)
        best_k, best_feats, best_cv = max(history, key=lambda x: (x[2], -x[0]))
        # 外部転移
        clf_transfer = clf_fn().fit(X_73[:, best_feats], y_shorts)
        pred_transfer = clf_transfer.predict(X_23[:, best_feats])
        acc_transfer = accuracy_score(y_survey, pred_transfer)
        corr_transfer = int(np.sum(pred_transfer == y_survey))
        feat_names = [FEATURE_COLS_11[f] for f in best_feats]
        return best_k, best_cv, corr_transfer, acc_transfer, feat_names

    dt1_k, dt1_cv, dt1_corr, dt1_acc, dt1_feats = run_73_rfe(lambda: DecisionTreeClassifier(max_depth=1, random_state=42))
    dt2_k, dt2_cv, dt2_corr, dt2_acc, dt2_feats = run_73_rfe(lambda: DecisionTreeClassifier(max_depth=2, min_samples_leaf=2, random_state=42))
    rf5_k, rf5_cv, rf5_corr, rf5_acc, rf5_feats = run_73_rfe(lambda: RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=2, random_state=42))

    df_auto_transfer = pd.DataFrame([
        {'model': 'Linear SVM (参考: 11/25)', 'best_k': 1, 'cv_acc': '56.9%', 'test_corr': '16/23', 'test_acc': '69.6%', 'selected_features': '動画尺'},
        {'model': 'ロジスティック回帰 (参考: 11/25)', 'best_k': 1, 'cv_acc': '57.0%', 'test_corr': '16/23', 'test_acc': '69.6%', 'selected_features': '動画尺'},
        {'model': '決定木 (depth=1)', 'best_k': dt1_k, 'cv_acc': f"{dt1_cv*100:.1f}%", 'test_corr': f"{dt1_corr}/23", 'test_acc': f"{dt1_acc*100:.1f}%", 'selected_features': ' + '.join([name_map[f] for f in dt1_feats])},
        {'model': '決定木 (depth=2)', 'best_k': dt2_k, 'cv_acc': f"{dt2_cv*100:.1f}%", 'test_corr': f"{dt2_corr}/23", 'test_acc': f"{dt2_acc*100:.1f}%", 'selected_features': ' + '.join([name_map[f] for f in dt2_feats])},
        {'model': 'ランダムフォレスト (depth=5)', 'best_k': rf5_k, 'cv_acc': f"{rf5_cv*100:.1f}%", 'test_corr': f"{rf5_corr}/23", 'test_acc': f"{rf5_acc*100:.1f}%", 'selected_features': ' + '.join([name_map[f] for f in rf5_feats])},
    ])
    auto_table_path = os.path.join(PROJECT_ROOT, "docs/paper/tables/exp4_auto_rfe_transfer_all_models.csv")
    df_auto_transfer.to_csv(auto_table_path, index=False)
    print("\n【73件側RFE自律選抜による全モデル外部転移比較】")
    print(df_auto_transfer.to_string(index=False))

    # ----------------------------------------------------
    # 3. 23件アンケート内部 SFS（前進選択）の集計
    # ----------------------------------------------------
    print("\n--- 3. 23件アンケート内部 SFS（前進選択）検証 ---")
    def run_survey_sfs(clf_fn):
        outer_preds = []
        selected_k_log = []
        feat_freq = {f: 0 for f in FEATURE_COLS_11}
        for i in range(n_survey):
            tr_idx = [j for j in range(n_survey) if j != i]
            te_idx = [i]
            X_tr, y_tr = X_23[tr_idx], y_survey[tr_idx]
            X_te, y_te = X_23[te_idx], y_survey[te_idx]

            selected = []
            rem = list(range(len(FEATURE_COLS_11)))
            best_overall_score = -1
            best_feats = []

            for step in range(len(FEATURE_COLS_11)):
                best_feat_this_step = None
                best_score_this_step = -1
                for f in rem:
                    cand = selected + [f]
                    in_preds = []
                    for k_in in range(len(X_tr)):
                        k_tr = [m for m in range(len(X_tr)) if m != k_in]
                        c = clf_fn()
                        c.fit(X_tr[k_tr][:, cand], y_tr[k_tr])
                        in_preds.append(c.predict(X_tr[[k_in]][:, cand])[0])
                    acc = np.mean(in_preds == y_tr)
                    if acc > best_score_this_step:
                        best_score_this_step = acc
                        best_feat_this_step = f
                
                selected.append(best_feat_this_step)
                rem.remove(best_feat_this_step)
                if best_score_this_step > best_overall_score:
                    best_overall_score = best_score_this_step
                    best_feats = list(selected)
                else:
                    break
            selected_k_log.append(len(best_feats))
            for f_idx in best_feats:
                feat_freq[FEATURE_COLS_11[f_idx]] += 1
            clf_out = clf_fn().fit(X_tr[:, best_feats], y_tr)
            outer_preds.append(clf_out.predict(X_te[:, best_feats])[0])
        corr = int(np.sum(outer_preds == y_survey))
        return corr, corr / n_survey, np.mean(selected_k_log), feat_freq

    dt1_sfs_corr, dt1_sfs_acc, dt1_sfs_k, dt1_sfs_freq = run_survey_sfs(lambda: DecisionTreeClassifier(max_depth=1, random_state=42))
    dt2_sfs_corr, dt2_sfs_acc, dt2_sfs_k, dt2_sfs_freq = run_survey_sfs(lambda: DecisionTreeClassifier(max_depth=2, min_samples_leaf=2, random_state=42))
    print(f"DT (depth=1) SFS: {dt1_sfs_corr}/23 ({dt1_sfs_acc*100:.1f}%), 平均選択数={dt1_sfs_k:.1f}")
    print(f"DT (depth=2) SFS: {dt2_sfs_corr}/23 ({dt2_sfs_acc*100:.1f}%), 平均選択数={dt2_sfs_k:.1f}")

    # ----------------------------------------------------
    # 4. 決定木（depth=2）最高精度78.3%における「誤分類5件」の事例・境界値分析
    # ----------------------------------------------------
    print("\n--- 4. 決定木（depth=2）最高精度モデルのルール抽出と誤分類5件の詳細分析 ---")
    core_pair = ['segment_length_sec', 'comment_semantic_variance']
    pair_idx = [FEATURE_COLS_11.index(f) for f in core_pair]

    # 73件で学習
    dt_best = DecisionTreeClassifier(max_depth=2, min_samples_leaf=2, random_state=42)
    dt_best.fit(X_73[:, pair_idx], y_shorts)

    tree_rules = export_text(dt_best, feature_names=['動画尺', 'コメント意味分散'])
    print("【決定木（depth=2）の抽出ルール】")
    print(tree_rules)

    pred_survey = dt_best.predict(X_23[:, pair_idx])
    prob_survey = dt_best.predict_proba(X_23[:, pair_idx])[:, 1]
    df_survey_eval = df_survey.copy()
    df_survey_eval['true_label'] = y_survey
    df_survey_eval['pred_label'] = pred_survey
    df_survey_eval['pred_prob'] = prob_survey
    df_survey_eval['is_correct'] = (df_survey_eval['true_label'] == df_survey_eval['pred_label'])

    df_mis = df_survey_eval[~df_survey_eval['is_correct']].copy()
    mis_cols = ['video_id', 'segment_id', 'segment_length_sec', 'comment_semantic_variance', 
                'question_ratio', 'Target_Satisfaction', 'true_label', 'pred_label']
    available_cols = [c for c in mis_cols if c in df_mis.columns]
    print(f"\n誤分類件数: {len(df_mis)} / 23 件")
    print(df_mis[available_cols].to_string(index=False))

    mis_path = os.path.join(PROJECT_ROOT, "docs/paper/tables/exp4_dt_best_misclassified_analysis.csv")
    df_mis.to_csv(mis_path, index=False)
    print(f"Saved misclassified analysis to {mis_path}")

    # 決定境界の可視化
    fig, ax = plt.subplots(figsize=(8, 6))
    x_min, x_max = X_23[:, pair_idx[0]].min() - 5, X_23[:, pair_idx[0]].max() + 5
    y_min, y_max = X_23[:, pair_idx[1]].min() - 0.05, X_23[:, pair_idx[1]].max() + 0.05
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    Z = dt_best.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.25, cmap=plt.cm.coolwarm)

    # 正解・不正解プロット
    corr_mask = df_survey_eval['is_correct']
    ax.scatter(df_survey_eval.loc[corr_mask, 'segment_length_sec'], 
               df_survey_eval.loc[corr_mask, 'comment_semantic_variance'], 
               c=df_survey_eval.loc[corr_mask, 'true_label'], cmap=plt.cm.coolwarm, 
               edgecolors='k', s=80, marker='o', label='正解 (18件)')
    ax.scatter(df_survey_eval.loc[~corr_mask, 'segment_length_sec'], 
               df_survey_eval.loc[~corr_mask, 'comment_semantic_variance'], 
               c='yellow', edgecolors='red', s=140, marker='^', linewidths=2, label='誤分類 (5件)')

    ax.set_xlabel("動画尺 (秒)", fontsize=11)
    ax.set_ylabel("コメント意味分散 (BERT)", fontsize=11)
    ax.set_title("決定木 (depth=2) 最高精度 78.3% の決定境界と誤分類サンプル", fontsize=12)
    ax.legend()
    plt.tight_layout()
    dt_boundary_png = os.path.join(PROJECT_ROOT, "docs/paper/figures/exp4_dt_decision_boundary_and_errors.png")
    dt_boundary_pdf = os.path.join(PROJECT_ROOT, "docs/paper/figures/exp4_dt_decision_boundary_and_errors.pdf")
    plt.savefig(dt_boundary_png, dpi=300, bbox_inches='tight')
    plt.savefig(dt_boundary_pdf, bbox_inches='tight')
    plt.close()
    print(f"Saved boundary figure to {dt_boundary_png} and {dt_boundary_pdf}")

if __name__ == '__main__':
    main()
