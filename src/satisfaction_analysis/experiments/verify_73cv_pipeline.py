# -*- coding: utf-8 -*-
"""
reproduce_and_verify_73cv_transfer.py
73件内部5分割CVによるパラメータ決定と、そのパラメータを用いた23件転移の完全検証スクリプト
"""
import sys, os, datetime
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, '/home/shota/work/year1')
from src.satisfaction_analysis.constants import FEATURE_NAMES_12, OUTLIER_SHORTS_IDS
from src.satisfaction_analysis.data_validator import load_and_validate_datasets

print(f"=== 実行開始時刻: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===")
df_survey, df_shorts = load_and_validate_datasets()
df_shorts_73 = df_shorts[~df_shorts['shorts_id'].isin(OUTLIER_SHORTS_IDS)].copy().reset_index(drop=True)

y_survey = (df_survey['Target_Satisfaction'] >= df_survey['Target_Satisfaction'].median()).astype(int).values
y_shorts = (df_shorts_73['like_rate'] >= df_shorts_73['like_rate'].median()).astype(int).values

FEATURE_COLS_11 = [f for f in FEATURE_NAMES_12 if f != 'pause_ratio']
X_73 = df_shorts_73[FEATURE_COLS_11].values
X_23 = df_survey[FEATURE_COLS_11].values

print(f"訓練データ: {len(X_73)}件, テストデータ: {len(X_23)}件")

print("\n" + "="*80)
print("【検証ステップ1】訓練データ（73件）内部の5分割交差検証 (StratifiedKFold) によるパラメータ探索")
print("="*80)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n--- 決定木 (DecisionTree) 深さ別 5-Fold CV スコア ---")
dt_cv_scores = {}
for d in [1, 2, 3, 4, 5, None]:
    scores = []
    for tr, val in cv.split(X_73, y_shorts):
        clf = DecisionTreeClassifier(max_depth=d, min_samples_leaf=2 if d!=1 else 1, random_state=42)
        clf.fit(X_73[tr], y_shorts[tr])
        scores.append(np.mean(clf.predict(X_73[val]) == y_shorts[val]))
    mean_sc = np.mean(scores)
    dt_cv_scores[d] = mean_sc
    print(f"  max_depth={str(d):4s}: 5分割CV平均精度 = {mean_sc*100:.2f}%")

best_dt_depth = max(dt_cv_scores, key=dt_cv_scores.get)
print(f"  ==> 73件データが選んだ最適深さ: max_depth = {best_dt_depth}")

print("\n--- ランダムフォレスト (RandomForest 100本) 深さ別 5-Fold CV スコア ---")
rf_cv_scores = {}
for d in [1, 2, 3, 4, 5, None]:
    scores = []
    for tr, val in cv.split(X_73, y_shorts):
        clf = RandomForestClassifier(n_estimators=100, max_depth=d, min_samples_leaf=2 if d!=1 else 1, random_state=42)
        clf.fit(X_73[tr], y_shorts[tr])
        scores.append(np.mean(clf.predict(X_73[val]) == y_shorts[val]))
    mean_sc = np.mean(scores)
    rf_cv_scores[d] = mean_sc
    print(f"  max_depth={str(d):4s}: 5分割CV平均精度 = {mean_sc*100:.2f}%")

best_rf_depth = max(rf_cv_scores, key=rf_cv_scores.get)
print(f"  ==> 73件データが選んだ最適深さ: max_depth = {best_rf_depth}")

print("\n" + "="*80)
print("【検証ステップ2】上記で決定されたモデルによる 73件学習 -> 23件テスト 転移精度")
print("="*80)

COMBINATIONS = [
    ('全11特徴量', FEATURE_COLS_11),
    ('疑問比率 単体', ['question_ratio']),
    ('動画尺 単体', ['segment_length_sec']),
    ('コメント意味分散 単体', ['comment_semantic_variance']),
    ('疑問比率 ＋ 動画尺', ['question_ratio', 'segment_length_sec']),
    ('動画尺 ＋ コメント意味分散', ['segment_length_sec', 'comment_semantic_variance']),
    ('疑問比率 ＋ コメント意味分散', ['question_ratio', 'comment_semantic_variance']),
    ('上位3変数 統合', ['question_ratio', 'segment_length_sec', 'comment_semantic_variance']),
]

results = []
for label, feats in COMBINATIONS:
    idx = [FEATURE_COLS_11.index(f) for f in feats]
    X_tr = X_73[:, idx]
    X_te = X_23[:, idx]
    
    # 決定木（73件最適: depth=1）
    dt_clf = DecisionTreeClassifier(max_depth=best_dt_depth, random_state=42).fit(X_tr, y_shorts)
    dt_preds = dt_clf.predict(X_te)
    dt_corr = int(np.sum(dt_preds == y_survey))
    
    # 決定木（参考比較: depth=2）
    dt2_clf = DecisionTreeClassifier(max_depth=2, min_samples_leaf=2, random_state=42).fit(X_tr, y_shorts)
    dt2_preds = dt2_clf.predict(X_te)
    dt2_corr = int(np.sum(dt2_preds == y_survey))

    # ランダムフォレスト（73件最適: depth=5）
    rf_clf = RandomForestClassifier(n_estimators=100, max_depth=best_rf_depth, min_samples_leaf=2, random_state=42).fit(X_tr, y_shorts)
    rf_preds = rf_clf.predict(X_te)
    rf_corr = int(np.sum(rf_preds == y_survey))

    # ランダムフォレスト（参考比較: depth=2）
    rf2_clf = RandomForestClassifier(n_estimators=100, max_depth=2, min_samples_leaf=2, random_state=42).fit(X_tr, y_shorts)
    rf2_preds = rf2_clf.predict(X_te)
    rf2_corr = int(np.sum(rf2_preds == y_survey))
    
    results.append({
        '特徴量セット': label,
        f'DT (73件最適: d={best_dt_depth})': f"{dt_corr}/23 ({dt_corr/23*100:.1f}%)",
        'DT (参考: d=2)': f"{dt2_corr}/23 ({dt2_corr/23*100:.1f}%)",
        f'RF (73件最適: d={best_rf_depth})': f"{rf_corr}/23 ({rf_corr/23*100:.1f}%)",
        'RF (参考: d=2)': f"{rf2_corr}/23 ({rf2_corr/23*100:.1f}%)",
    })

res_df = pd.DataFrame(results)
print(res_df.to_string(index=False))

# 実測値の正誤内訳（動画尺＋意味分散のRF depth=5）
idx_v = [FEATURE_COLS_11.index(f) for f in ['segment_length_sec', 'comment_semantic_variance']]
best_rf_model = RandomForestClassifier(n_estimators=100, max_depth=best_rf_depth, min_samples_leaf=2, random_state=42).fit(X_73[:, idx_v], y_shorts)
preds_v = best_rf_model.predict(X_23[:, idx_v])
print(f"\n【動画尺＋意味分散 RF(depth={best_rf_depth}) のサンプル別正誤内訳】")
for s_idx in range(len(y_survey)):
    correct_mark = "OK" if preds_v[s_idx] == y_survey[s_idx] else "NG"
    print(f"  Sample {s_idx+1:2d}: True={y_survey[s_idx]}, Pred={preds_v[s_idx]} [{correct_mark}]")

print(f"\n=== 実行完了時刻: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===")
