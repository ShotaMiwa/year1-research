# -*- coding: utf-8 -*-
"""
generate_exp5_summary_figures.py

1202進捗報告（PI＋セット別HPO基準）向けの統合比較表・図表、および
3変数統合 DT (max_depth=None, min_samples_leaf=3) のルール・誤分類詳細を出力する。
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'IPAGothic'

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

PROJECT_ROOT = "/home/shota/work/year1"
sys.path.insert(0, PROJECT_ROOT)

from src.satisfaction_analysis.constants import FEATURE_NAMES_12, OUTLIER_SHORTS_IDS
from src.satisfaction_analysis.data_validator import load_and_validate_datasets


def main():
    df_survey, df_shorts = load_and_validate_datasets()
    df_shorts_73 = df_shorts[~df_shorts['shorts_id'].isin(OUTLIER_SHORTS_IDS)].copy().reset_index(drop=True)
    y_survey = (df_survey['Target_Satisfaction'] >= df_survey['Target_Satisfaction'].median()).astype(int).values
    y_shorts = (df_shorts_73['like_rate'] >= df_shorts_73['like_rate'].median()).astype(int).values
    n_survey = len(df_survey)

    # 1. 3変数統合 DT (max_depth=None, min_samples_leaf=3) のルール・誤分類検証
    core3_cols = ["question_ratio", "segment_length_sec", "comment_semantic_variance"]
    X_73_c3 = df_shorts_73[core3_cols].values
    X_23_c3 = df_survey[core3_cols].values

    clf_best_dt = DecisionTreeClassifier(max_depth=None, min_samples_leaf=3, random_state=42).fit(X_73_c3, y_shorts)
    print("=== Core3 DT (depth=None, leaf=3) Tree Rules ===")
    print(f"Actual tree depth: {clf_best_dt.get_depth()}, n_leaves: {clf_best_dt.get_n_leaves()}")
    print(export_text(clf_best_dt, feature_names=["疑問比率", "動画尺", "コメント意味分散"]))

    preds_c3 = clf_best_dt.predict(X_23_c3)
    corr_c3 = int(np.sum(preds_c3 == y_survey))
    print(f"Core3 DT External Transfer Accuracy: {corr_c3}/{n_survey} ({corr_c3/n_survey*100:.1f}%)")

    df_eval = df_survey.copy()
    df_eval["true_label"] = y_survey
    df_eval["pred_label"] = preds_c3
    df_eval["is_correct"] = (y_survey == preds_c3)
    df_mis = df_eval[~df_eval["is_correct"]].copy()
    show_cols = [
        "セグメント", "開始時刻", "終了時刻", "segment_length_sec",
        "question_ratio", "comment_semantic_variance", "Target_Satisfaction",
        "Factor_Information", "true_label", "pred_label"
    ]
    print("\n=== Core3 DT Misclassified Samples ===")
    print(df_mis[show_cols].to_string(index=False))

    mis_csv = os.path.join(PROJECT_ROOT, "docs/paper/tables/exp5_dt_core3_hpo_misclassified.csv")
    df_mis.to_csv(mis_csv, index=False)

    # 2. 全モデル統合比較 (SVM, LR vs DT[セット別HPO], RF[セット別HPO])
    df_exp5 = pd.read_csv(os.path.join(PROJECT_ROOT, "docs/paper/tables/exp5_pi_subset_hpo_transfer_results.csv"))
    FEATURE_COLS_11 = [f for f in FEATURE_NAMES_12 if f != 'pause_ratio']

    sets_to_compare = [
        ("全11特徴量\n(ベースライン)", FEATURE_COLS_11, "全11特徴量"),
        ("疑問比率\n単体", ["question_ratio"], "疑問比率単体"),
        ("動画尺\n単体", ["segment_length_sec"], "動画尺単体"),
        ("コメント意味分散\n単体", ["comment_semantic_variance"], "コメント意味分散単体"),
        ("疑問比率＋動画尺\n(2変数)", ["question_ratio", "segment_length_sec"], "疑問比率+動画尺"),
        ("動画尺＋意味分散\n(2変数)", ["segment_length_sec", "comment_semantic_variance"], "動画尺+コメント意味分散"),
        ("疑問比率＋意味分散\n(2変数)", ["question_ratio", "comment_semantic_variance"], "疑問比率+コメント意味分散"),
        ("上位3変数統合\n(疑問+尺+意味分散)", ["question_ratio", "segment_length_sec", "comment_semantic_variance"], "疑問比率+動画尺+コメント意味分散"),
    ]

    comp_rows = []
    for disp_lbl, feats, exp5_key in sets_to_compare:
        sc_73 = StandardScaler()
        X_tr = sc_73.fit_transform(df_shorts_73[feats].values)
        sc_23 = StandardScaler()
        X_te = sc_23.fit_transform(df_survey[feats].values)

        svm_c = int(np.sum(SVC(kernel='linear', C=1.0, random_state=42).fit(X_tr, y_shorts).predict(X_te) == y_survey))
        lr_c = int(np.sum(LogisticRegression(C=1.0, random_state=42, max_iter=1000).fit(X_tr, y_shorts).predict(X_te) == y_survey))

        row_e5 = df_exp5[df_exp5['feature_set'] == exp5_key].iloc[0]
        dt_c = int(row_e5['dt_transfer_corr'])
        rf_c = int(row_e5['rf_transfer_corr'])

        comp_rows.append({
            'label': disp_lbl,
            'label_flat': disp_lbl.replace('\n', ' '),
            'svm_acc': svm_c / n_survey * 100,
            'lr_acc': lr_c / n_survey * 100,
            'dt_acc': dt_c / n_survey * 100,
            'rf_acc': rf_c / n_survey * 100,
            'svm_str': f"{svm_c}/23 ({svm_c/23*100:.1f}%)",
            'lr_str': f"{lr_c}/23 ({lr_c/23*100:.1f}%)",
            'dt_str': f"{dt_c}/23 ({dt_c/23*100:.1f}%) [d={row_e5['dt_best_depth']},l={row_e5['dt_best_leaf']}]",
            'rf_str': f"{rf_c}/23 ({rf_c/23*100:.1f}%) [d={row_e5['rf_best_depth']},l={row_e5['rf_best_leaf']}]",
        })

    df_comp = pd.DataFrame(comp_rows)
    comp_csv = os.path.join(PROJECT_ROOT, "docs/paper/tables/exp5_all_models_hpo_transfer_comparison.csv")
    df_comp.to_csv(comp_csv, index=False)
    print("\n=== All Models Comparison Table (Set-wise HPO) ===")
    print(df_comp[['label_flat', 'svm_str', 'lr_str', 'dt_str', 'rf_str']].to_string(index=False))

    # 統合比較図
    fig, ax = plt.subplots(figsize=(13, 6.2))
    x = np.arange(len(df_comp))
    w = 0.20
    ax.bar(x - 1.5*w, df_comp['svm_acc'], width=w, label='Linear SVM', color='#1f77b4', alpha=0.9)
    ax.bar(x - 0.5*w, df_comp['lr_acc'], width=w, label='ロジスティック回帰', color='#9467bd', alpha=0.9)
    ax.bar(x + 0.5*w, df_comp['dt_acc'], width=w, label='決定木 (セット別HPO)', color='#ff7f0e', alpha=0.9)
    ax.bar(x + 1.5*w, df_comp['rf_acc'], width=w, label='ランダムフォレスト (セット別HPO)', color='#2ca02c', alpha=0.9)

    ax.axhline(50.0, color='gray', linestyle=':', linewidth=1.1, label='チャンスレート (50%)')
    ax.axhline(73.9, color='#1f77b4', linestyle='--', linewidth=1.0, alpha=0.7, label='線形モデル最高 (73.9%)')
    ax.axhline(78.3, color='#d62728', linestyle='-.', linewidth=1.1, alpha=0.8, label='全モデル最高 (78.3%)')

    ax.set_xticks(x)
    ax.set_xticklabels(df_comp['label'], fontsize=9)
    ax.set_ylabel('外部転移的中率 (73件学習 → 23件テスト, %)', fontsize=10.5)
    ax.set_title('全モデル外部転移精度の完全比較（決定木・RFは特徴量セット別HPO適用）', fontsize=12.5)
    ax.set_ylim(0, 92)
    ax.legend(loc='upper left', ncol=2, fontsize=8.5)

    for i, r in df_comp.iterrows():
        for offset, col in [(-1.5*w, 'svm_acc'), (-0.5*w, 'lr_acc'), (0.5*w, 'dt_acc'), (1.5*w, 'rf_acc')]:
            val = r[col]
            ax.text(i + offset, val + 1.0, f"{val:.1f}", ha='center', va='bottom', fontsize=7, rotation=90)

    plt.tight_layout()
    fig_png = os.path.join(PROJECT_ROOT, "docs/paper/figures/exp5_all_models_hpo_transfer_comparison.png")
    fig_pdf = os.path.join(PROJECT_ROOT, "docs/paper/figures/exp5_all_models_hpo_transfer_comparison.pdf")
    plt.savefig(fig_png, dpi=300, bbox_inches='tight')
    plt.savefig(fig_pdf, bbox_inches='tight')
    plt.close()
    print(f"\nSaved {comp_csv} and {fig_png}")


if __name__ == '__main__':
    main()
