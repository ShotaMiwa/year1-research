# -*- coding: utf-8 -*-
"""
evaluate_heatmap_and_no_heatmap_experiments.py

1. 【実験1 (方針B)】:
   ヒートマップが完全取得できたShorts動画（65本、外れ値除去後は61本）を訓練データとし、
   ヒートマップ（hm_mean, hm_max）を含む特徴量セットで弱教師学習 -> アンケート23本を未知予測。

2. 【実験2 (アンケート自己学習・ヒートマップなし検証)】:
   アンケートデータ（N=23）自身のLOO-CVにおいて、
   ヒートマップ特徴量を除外した音響・字幕・チャット特徴量で線形モデル（SVM / LogReg）を再評価。
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score

PROJECT_ROOT = Path("/home/shota/work/year1")
EXTENDED_CSV = PROJECT_ROOT / "data/processed/extended_feature_matrix_77.csv"
SURVEY_CSV = PROJECT_ROOT / "data/processed/feature_matrix.csv"

OUTLIER_SHORTS_IDS = [
    '3SGozGZy7os', # 36万回
    'Msd39_BhMqU', # 11万回
    '4KMwiyfGxA0', # 374回
    'UEvV6gO5l88', # 534回
]

# 共通特徴量
FEATS_COMMON11 = [
    'comment_rate', 'grass_ratio', 'question_ratio', 'exclamation_ratio',
    'sentiment_polarity', 'subtitle_sentiment_polarity', 'speech_rate',
    'pause_ratio', 'sub_comment_similarity', 'comment_semantic_variance',
    'segment_length_sec'
]

# ヒートマップ含む特徴量（13特徴量）
FEATS_WITH_HM13 = FEATS_COMMON11 + ['hm_mean', 'hm_max']


def run_experiment_1_policy_b():
    print("=" * 70)
    print("【実験1 (方針B)】: ヒートマップ完全取得データ（N=65 / 健全N=61）による逆転移")
    print("=" * 70)
    
    df_ext = pd.read_csv(EXTENDED_CSV)
    df_survey = pd.read_csv(SURVEY_CSV)
    
    # ヒートマップが有効なサンプルのみ抽出 (N=65)
    df_valid_65 = df_ext[df_ext['hm_mean'].notnull()].copy()
    # 外れ値除去 (健全N=61)
    df_clean_61 = df_valid_65[~df_valid_65['shorts_id'].isin(OUTLIER_SHORTS_IDS)].copy()
    
    print(f"ヒートマップ完全取得サンプル: {len(df_valid_65)} 本")
    print(f"外れ値除去後の健全サンプル: {len(df_clean_61)} 本")
    
    # ドメイン内Z-Scoreの算出
    for col in FEATS_WITH_HM13:
        df_clean_61[f"{col}_zscore"] = (df_clean_61[col] - df_clean_61[col].mean()) / df_clean_61[col].std()
        df_survey[f"{col}_zscore"] = (df_survey[col] - df_survey[col].mean()) / df_survey[col].std()

    y_train = (df_clean_61['like_rate'] >= df_clean_61['like_rate'].median()).astype(int).values
    y_test = (df_survey['Target_Satisfaction'] >= df_survey['Target_Satisfaction'].median()).astype(int).values

    # 特徴量セットの比較
    fsets = {
        "全13特徴量 [ヒートマップあり Z-Score]": [f"{c}_zscore" for c in FEATS_WITH_HM13],
        "全11特徴量 [ヒートマップなし Z-Score]": [f"{c}_zscore" for c in FEATS_COMMON11],
        "SFS自律選択Top-2 [語彙多様性+動画尺]": ['comment_semantic_variance_zscore', 'segment_length_sec_zscore'],
        "先行最良2特徴量 [疑問文+動画尺]": ['question_ratio_zscore', 'segment_length_sec_zscore'],
        "ヒートマップ単体2特徴量 [hm_mean + hm_max]": ['hm_mean_zscore', 'hm_max_zscore'],
    }

    models = [
        ("Linear SVM (C=0.05)", SVC(kernel='linear', C=0.05, random_state=42)),
        ("Linear SVM (C=1.0)", SVC(kernel='linear', C=1.0, random_state=42)),
        ("Logistic Regression (L2, C=1.0)", LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', random_state=42)),
        ("Logistic Regression (L1, C=1.0)", LogisticRegression(penalty='l1', C=1.0, solver='liblinear', random_state=42)),
    ]

    results = []
    for fset_name, cols in fsets.items():
        X_train = df_clean_61[cols].values
        X_test = df_survey[cols].values
        
        for m_name, clf in models:
            clf.fit(X_train, y_train)
            pred = clf.predict(X_test)
            
            bacc = balanced_accuracy_score(y_test, pred)
            acc = accuracy_score(y_test, pred)
            f1 = f1_score(y_test, pred, average='macro')
            correct = sum(y_test == pred)
            
            results.append({
                "condition": "方針B (健全61本)",
                "feature_set": fset_name,
                "n_feats": len(cols),
                "model": m_name,
                "test_bacc": bacc,
                "test_acc": acc,
                "test_f1": f1,
                "correct_count": f"{correct}/{len(y_test)}"
            })

    res_df = pd.DataFrame(results)
    out_csv = PROJECT_ROOT / "進捗報告用/20261118/tables/exp_policy_b_heatmap_results.csv"
    res_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved Experiment 1 to {out_csv}")
    return res_df


def run_experiment_2_survey_no_heatmap_loocv():
    print("\n" + "=" * 70)
    print("【実験2】: アンケートデータ（N=23）LOO-CVにおけるヒートマップ有無の比較")
    print("=" * 70)
    
    df = pd.read_csv(SURVEY_CSV)
    y = (df['Target_Satisfaction'] >= df['Target_Satisfaction'].median()).astype(int).values
    n = len(df)

    # 1. 全12特徴量（前回：ヒートマップあり）
    feats_with_hm = [
        'comment_rate', 'grass_ratio', 'question_ratio', 'exclamation_ratio',
        'sentiment_polarity', 'subtitle_sentiment_polarity', 'speech_rate',
        'pause_ratio', 'sub_comment_similarity', 'comment_semantic_variance',
        'segment_length_sec', 'hm_mean'
    ]
    
    # 2. 全11特徴量（今回：ヒートマップなし）
    feats_no_hm = [
        'comment_rate', 'grass_ratio', 'question_ratio', 'exclamation_ratio',
        'sentiment_polarity', 'subtitle_sentiment_polarity', 'speech_rate',
        'pause_ratio', 'sub_comment_similarity', 'comment_semantic_variance',
        'segment_length_sec'
    ]

    fset_dict = {
        "全12特徴量 (ヒートマップあり)": feats_with_hm,
        "全11特徴量 (ヒートマップなし)": feats_no_hm
    }

    models = [
        ("Linear SVM (C=1.0)", lambda: SVC(kernel='linear', C=1.0, random_state=42)),
        ("Logistic Regression (L2, C=1.0)", lambda: LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', random_state=42)),
        ("Logistic Regression (L1, C=1.0)", lambda: LogisticRegression(penalty='l1', C=1.0, solver='liblinear', random_state=42)),
    ]

    results = []

    for f_label, cols in fset_dict.items():
        X = df[cols].values
        
        for m_name, m_fn in models:
            preds = []
            
            for i in range(n):
                # LOO-CV 分割
                train_idx = [j for j in range(n) if j != i]
                test_idx = [i]
                
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X[train_idx])
                X_test = scaler.transform(X[test_idx])
                
                clf = m_fn()
                clf.fit(X_train, y[train_idx])
                p = clf.predict(X_test)[0]
                preds.append(p)
                
            preds = np.array(preds)
            bacc = balanced_accuracy_score(y, preds)
            acc = accuracy_score(y, preds)
            f1 = f1_score(y, preds, average='macro')
            correct = sum(y == preds)
            
            results.append({
                "condition": "アンケート自己LOO-CV (N=23)",
                "feature_set": f_label,
                "n_feats": len(cols),
                "model": m_name,
                "bacc": bacc,
                "acc": acc,
                "f1": f1,
                "correct_count": f"{correct}/{n}"
            })

    res_df = pd.DataFrame(results)
    out_csv = PROJECT_ROOT / "進捗報告用/20261118/tables/exp_survey_loocv_heatmap_vs_no_heatmap.csv"
    res_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved Experiment 2 to {out_csv}")
    return res_df


if __name__ == "__main__":
    df1 = run_experiment_1_policy_b()
    df2 = run_experiment_2_survey_no_heatmap_loocv()
