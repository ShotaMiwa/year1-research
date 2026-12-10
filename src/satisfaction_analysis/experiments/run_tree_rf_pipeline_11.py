# -*- coding: utf-8 -*-
"""
run_tree_rf_pipeline_11.py
決定木・ランダムフォレストにおける完全同条件検証スクリプト
（全11特徴量、ポーズ比率除外、SFS、RFE、コア特徴量外部転移）
"""
import sys, os
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, '/home/shota/work/year1')
from src.satisfaction_analysis.constants import FEATURE_NAMES_12, OUTLIER_SHORTS_IDS
from src.satisfaction_analysis.data_validator import load_and_validate_datasets

df_survey, df_shorts = load_and_validate_datasets()
df_shorts_73 = df_shorts[~df_shorts['shorts_id'].isin(OUTLIER_SHORTS_IDS)].copy().reset_index(drop=True)

y_survey = (df_survey['Target_Satisfaction'] >= df_survey['Target_Satisfaction'].median()).astype(int).values
y_shorts = (df_shorts_73['like_rate'] >= df_shorts_73['like_rate'].median()).astype(int).values
n_survey = len(df_survey)

FEATURE_COLS_11 = [f for f in FEATURE_NAMES_12 if f != 'pause_ratio']
X_23 = df_survey[FEATURE_COLS_11].values
X_73 = df_shorts_73[FEATURE_COLS_11].values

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

print("="*80)
print("【第1実験】73件全量における初期11特徴量の重要度 (feature_importances_)")
print("="*80)

dt_init = DecisionTreeClassifier(max_depth=2, min_samples_leaf=2, random_state=42).fit(X_73, y_shorts)
rf_init = RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=2, random_state=42).fit(X_73, y_shorts)

df_imp = pd.DataFrame({
    'feature': FEATURE_COLS_11,
    'feature_jp': [name_map[f] for f in FEATURE_COLS_11],
    'dt_importance': dt_init.feature_importances_,
    'rf_importance': rf_init.feature_importances_
}).sort_values('rf_importance', ascending=False).reset_index(drop=True)
df_imp['rank'] = range(1, len(df_imp)+1)
print(df_imp[['rank', 'feature_jp', 'feature', 'dt_importance', 'rf_importance']].to_string(index=False))

print("\n" + "="*80)
print("【第2実験】全11特徴量投入時の 73件学習 -> 23件テスト 転移精度")
print("="*80)
pred_dt_all = dt_init.predict(X_23)
corr_dt_all = int(np.sum(pred_dt_all == y_survey))
pred_rf_all = rf_init.predict(X_23)
corr_rf_all = int(np.sum(pred_rf_all == y_survey))
print(f"全11特徴量 決定木 (depth=2) 転移的中率       : {corr_dt_all:2d}/{n_survey} ({corr_dt_all/n_survey*100:.1f}%)")
print(f"全11特徴量 ランダムフォレスト (depth=3) 転移的中率: {corr_rf_all:2d}/{n_survey} ({corr_rf_all/n_survey*100:.1f}%)")


# ==============================================================================
# SFS & RFE アンケート内部 Nested CV (23分割)
# ==============================================================================
def run_sfs_survey_nested(clf_fn):
    outer_preds = []
    selected_k_log = []
    feat_freq = {f: 0 for f in FEATURE_COLS_11}
    for i in range(n_survey):
        tr_idx = [j for j in range(n_survey) if j != i]
        te_idx = [i]
        df_tr = df_survey.iloc[tr_idx].reset_index(drop=True)
        y_tr = y_survey[tr_idx]
        df_te = df_survey.iloc[te_idx].reset_index(drop=True)
        y_te = y_survey[te_idx]
        
        X_in_all = df_tr[FEATURE_COLS_11].values
        X_te_val = df_te[FEATURE_COLS_11].values
        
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
                for k_in in range(len(df_tr)):
                    k_tr = [m for m in range(len(df_tr)) if m != k_in]
                    c = clf_fn()
                    c.fit(X_in_all[k_tr][:, cand], y_tr[k_tr])
                    in_preds.append(c.predict(X_in_all[[k_in]][:, cand])[0])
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
            
        clf_out = clf_fn().fit(X_in_all[:, best_feats], y_tr)
        outer_preds.append(clf_out.predict(X_te_val[:, best_feats])[0])
        
    corr = int(np.sum(outer_preds == y_survey))
    return corr, corr / n_survey, np.mean(selected_k_log), feat_freq

def run_rfe_survey_nested(clf_fn):
    outer_preds = []
    selected_k_log = []
    feat_freq = {f: 0 for f in FEATURE_COLS_11}
    for i in range(n_survey):
        tr_idx = [j for j in range(n_survey) if j != i]
        te_idx = [i]
        df_tr = df_survey.iloc[tr_idx].reset_index(drop=True)
        y_tr = y_survey[tr_idx]
        df_te = df_survey.iloc[te_idx].reset_index(drop=True)
        y_te = y_survey[te_idx]
        
        X_in_all = df_tr[FEATURE_COLS_11].values
        X_te_val = df_te[FEATURE_COLS_11].values
        
        current = list(range(len(FEATURE_COLS_11)))
        rfe_history = []
        
        while len(current) >= 1:
            k = len(current)
            in_preds = []
            for k_in in range(len(df_tr)):
                k_tr = [m for m in range(len(df_tr)) if m != k_in]
                c = clf_fn()
                c.fit(X_in_all[k_tr][:, current], y_tr[k_tr])
                in_preds.append(c.predict(X_in_all[[k_in]][:, current])[0])
            inner_acc = np.mean(in_preds == y_tr)
            rfe_history.append((k, list(current), inner_acc))
            if k == 1:
                break
            clf_full = clf_fn().fit(X_in_all[:, current], y_tr)
            worst = np.argmin(clf_full.feature_importances_)
            current.pop(worst)
            
        best_entry = max(rfe_history, key=lambda x: (x[2], -x[0]))
        best_k, best_feats, _ = best_entry
        selected_k_log.append(best_k)
        for f_idx in best_feats:
            feat_freq[FEATURE_COLS_11[f_idx]] += 1
            
        clf_out = clf_fn().fit(X_in_all[:, best_feats], y_tr)
        outer_preds.append(clf_out.predict(X_te_val[:, best_feats])[0])
        
    corr = int(np.sum(outer_preds == y_survey))
    return corr, corr / n_survey, np.mean(selected_k_log), feat_freq

print("\n" + "="*80)
print("【第3実験】アンケート内部 Nested CV (SFS & RFE)")
print("="*80)
models_to_test = [
    ("DecisionTree (depth=1)", lambda: DecisionTreeClassifier(max_depth=1, random_state=42)),
    ("DecisionTree (depth=2)", lambda: DecisionTreeClassifier(max_depth=2, min_samples_leaf=2, random_state=42)),
    ("RandomForest (depth=3)", lambda: RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=2, random_state=42)),
]

for name, fn in models_to_test:
    c_sfs, a_sfs, k_sfs, freq_sfs = run_sfs_survey_nested(fn)
    c_rfe, a_rfe, k_rfe, freq_rfe = run_rfe_survey_nested(fn)
    print(f"[{name}]")
    print(f"  SFS : {c_sfs:2d}/{n_survey} ({a_sfs*100:.1f}%), 平均選択特徴量数={k_sfs:.1f}")
    top_sfs = sorted(freq_sfs.items(), key=lambda x: x[1], reverse=True)[:3]
    print(f"        上位選抜特徴量: {[(name_map[f], cnt) for f, cnt in top_sfs]}")
    print(f"  RFE : {c_rfe:2d}/{n_survey} ({a_rfe*100:.1f}%), 平均選択特徴量数={k_rfe:.1f}")
    top_rfe = sorted(freq_rfe.items(), key=lambda x: x[1], reverse=True)[:3]
    print(f"        上位選抜特徴量: {[(name_map[f], cnt) for f, cnt in top_rfe]}")

print("\n" + "="*80)
print("【第4実験】上位3コア特徴量の全組み合わせ外部転移 (73件学習 -> 23件テスト)")
print("="*80)
COMBINATIONS = [
    ('疑問比率 単体', ['question_ratio']),
    ('動画尺 単体', ['segment_length_sec']),
    ('コメント意味分散 単体', ['comment_semantic_variance']),
    ('疑問比率 ＋ 動画尺', ['question_ratio', 'segment_length_sec']),
    ('動画尺 ＋ コメント意味分散', ['segment_length_sec', 'comment_semantic_variance']),
    ('疑問比率 ＋ コメント意味分散', ['question_ratio', 'comment_semantic_variance']),
    ('上位3変数 統合', ['question_ratio', 'segment_length_sec', 'comment_semantic_variance']),
]

transfer_rows = []
for label, feats in COMBINATIONS:
    idx = [FEATURE_COLS_11.index(f) for f in feats]
    X_tr = X_73[:, idx]
    X_te = X_23[:, idx]
    
    # DT depth=1, DT depth=2, RF depth=3
    dt1 = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X_tr, y_shorts)
    p_dt1 = dt1.predict(X_te)
    corr_dt1 = int(np.sum(p_dt1 == y_survey))
    
    dt2 = DecisionTreeClassifier(max_depth=2, min_samples_leaf=2, random_state=42).fit(X_tr, y_shorts)
    p_dt2 = dt2.predict(X_te)
    corr_dt2 = int(np.sum(p_dt2 == y_survey))
    
    rf = RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=2, random_state=42).fit(X_tr, y_shorts)
    p_rf = rf.predict(X_te)
    corr_rf = int(np.sum(p_rf == y_survey))
    
    transfer_rows.append({
        '特徴量セット': label,
        '構成特徴量': ' + '.join(feats),
        'DT (depth=1)': f"{corr_dt1}/23 ({corr_dt1/23*100:.1f}%)",
        'DT (depth=2)': f"{corr_dt2}/23 ({corr_dt2/23*100:.1f}%)",
        'RF (depth=3)': f"{corr_rf}/23 ({corr_rf/23*100:.1f}%)"
    })

df_trans = pd.DataFrame(transfer_rows)
print(df_trans[['特徴量セット', 'DT (depth=1)', 'DT (depth=2)', 'RF (depth=3)']].to_string(index=False))
