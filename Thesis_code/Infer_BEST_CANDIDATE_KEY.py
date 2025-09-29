import datetime
import logging
import os
import numpy as np
import pandas as pd
import torch
import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, BitsAndBytesConfig
from transformers.trainer_callback import TrainerCallback
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
import typing as tp
from datasets import Dataset
import random
from dataclasses import dataclass
from transformers import DataCollatorWithPadding
import re
import pprint
import time
import gc
import ipaddress
from format_utilities import *
from scipy.stats import chi2_contingency
import traceback

def find_best_key_by_contextual_count(
    df: pd.DataFrame,
    min_contextual_threshold=0.8,  # 80% of groups must be contextual
    min_data_coverage=0.6,        # Column must have 60%+ non-null data
    max_key_uniqueness=0.8,       # Key shouldn't be too unique (not an ID)
    min_key_uniqueness=0.001,     # Key shouldn't be too constant
    min_contextual_columns=2      # Need at least 2 contextual columns
) -> tuple[str, list[str]]:
    print("[INFO] Starting pure statistical key detection based on contextual column count...")
    
    # Step 1: Find all potential key candidates based on basic stats only
    potential_keys = []
    
    for col in df.columns:
        unique_ratio = df[col].nunique() / len(df)
        non_null_ratio = df[col].notna().sum() / len(df)
        
        if non_null_ratio < 0.8: 
            continue
        if unique_ratio > max_key_uniqueness: 
            continue
        if unique_ratio < min_key_uniqueness: 
            continue
            
        potential_keys.append({
            'column': col,
            'unique_ratio': unique_ratio,
            'non_null_ratio': non_null_ratio
        })
    
    print(f"[INFO] Found {len(potential_keys)} potential key candidates")
    for key_info in potential_keys:
        print(f"  - {key_info['column']}: {key_info['unique_ratio']:.4f} uniqueness, {key_info['non_null_ratio']:.3f} coverage")

    key_contextual_scores = []
    for key_info in potential_keys:
        candidate_key = key_info['column']
        print(f"\n[ANALYZE] Testing {candidate_key} as potential key...")
        
        try:
            contextual_columns = find_contextual_columns_pure(
                df, candidate_key, min_contextual_threshold, min_data_coverage
            )
            
            if len(contextual_columns) >= min_contextual_columns:
                key_contextual_scores.append({
                    'key': candidate_key,
                    'contextual_columns': contextual_columns,
                    'contextual_count': len(contextual_columns),
                    'unique_ratio': key_info['unique_ratio'],
                    'non_null_ratio': key_info['non_null_ratio'],
                    'score': len(contextual_columns) * 10 + (1 - key_info['unique_ratio']) * 2 + key_info['non_null_ratio']
                })
                
                print(f"[SUCCESS] {candidate_key}: Found {len(contextual_columns)} contextual columns")
                print(f"          Contextuals: {contextual_columns}")
            else:
                print(f"[SKIP] {candidate_key}: Only {len(contextual_columns)} contextual columns (need >= {min_contextual_columns})")
                
        except Exception as e:
            print(f"[ERROR] Failed to analyze {candidate_key}: {e}")
            continue
    
    if not key_contextual_scores:
        raise ValueError(f"No keys found with at least {min_contextual_columns} contextual columns")
    
    key_contextual_scores.sort(key=lambda x: x['score'], reverse=True)
    
    print(f"\n[RESULTS] Key candidates ranked by contextual column count:")
    for i, key_score in enumerate(key_contextual_scores):
        print(f"  {i+1}. {key_score['key']}: {key_score['contextual_count']} contextual columns (score: {key_score['score']:.1f})")
        print(f"     Contextuals: {key_score['contextual_columns']}")

    best_key = key_contextual_scores[0]
    
    print(f"\n[SELECTED] Best key: {best_key['key']}")
    print(f"           Contextual columns ({len(best_key['contextual_columns'])}): {best_key['contextual_columns']}")
    print(f"           Key stats: {best_key['unique_ratio']:.4f} uniqueness, {best_key['non_null_ratio']:.3f} coverage")
    
    return best_key['key'], best_key['contextual_columns']

def bin_numerical_column(series, n_bins=4):
    try:
        return pd.qcut(series.dropna(), q=n_bins, duplicates='drop')
    except Exception:
        return None


def is_valid_contextual(series, min_unique=2, const_threshold=0.99):
    if series.isna().all():
        return False
    if series.nunique(dropna=True) < min_unique:
        return False
    if series.value_counts(normalize=True, dropna=True).max() > const_threshold:
        return False
    return True

def enhanced_infer_best_candidate_key_semantic(
    df: pd.DataFrame, 
    column_type_map: dict = None, 
    cramer_threshold=0.3, 
    use_statistical_scoring=True,
    fd_confidence_threshold=0.95
) -> tuple[str, list[str]]:

    
    print("[INFO] Starting enhanced candidate key inference...")
    

    key_candidates = find_statistical_key_candidates(df, max_candidates=10) 
    
    if not key_candidates:
        raise ValueError("No key candidates found.")

    print(f"[INFO] Key candidates: {key_candidates}")

    candidate_scores = []
    
    for candidate in key_candidates:
        score_info = score_candidate_key(
            df, candidate, column_type_map, cramer_threshold, 
            use_statistical_scoring, fd_confidence_threshold
        )
        if score_info:
            candidate_scores.append(score_info)
    
    if not candidate_scores:
        raise ValueError("No viable candidates found after scoring.")

    best_candidate = max(candidate_scores, key=lambda x: (len(x['contextuals']), x['composite_score']))

    best_candidate['contextuals'] = [
    col for col in best_candidate['contextuals'] if not df[col].isna().all()
]
    
    print(f"[INFO] Best candidate key: {best_candidate['key']}")
    print(f"[INFO] Composite score: {best_candidate['composite_score']:.3f}")
    print(f"[INFO] Contextual columns: {len(best_candidate['contextuals'])}")
    print(f"[INFO] Statistical evidence: {best_candidate['evidence']}")

    
    return best_candidate['key'], best_candidate['contextuals']


def find_statistical_key_candidates(df: pd.DataFrame, max_candidates=10) -> list[str]:

    candidates = []
    
    for col in df.columns:
        unique_ratio = df[col].nunique() / len(df)
        non_null_ratio = df[col].notna().sum() / len(df)
        
        if 0.001 <= unique_ratio <= 0.8 and non_null_ratio >= 0.8:
            
            contextual_count = count_contextual_columns(df, col)
            
            if contextual_count > 0:
                candidates.append({
                    'column': col,
                    'unique_ratio': unique_ratio,
                    'non_null_ratio': non_null_ratio,
                    'contextual_count': contextual_count,
                    'score': contextual_count * 10 + non_null_ratio * 2 + (1 - unique_ratio) 
                })
    
    candidates.sort(key=lambda x: x['score'], reverse=True)
    
    print(f"[INFO] Statistical candidate analysis:")
    for i, candidate in enumerate(candidates[:max_candidates]):
        print(f"  {i+1}. {candidate['column']}: {candidate['contextual_count']} contextuals, "
              f"{candidate['unique_ratio']:.4f} uniqueness, {candidate['non_null_ratio']:.3f} coverage")
    
    return [c['column'] for c in candidates[:max_candidates]]


def count_contextual_columns(df: pd.DataFrame, candidate_col: str) -> int:
    contextual_count = 0
    try:
        grouped = df.groupby(candidate_col)
    except Exception:
        return 0
    
    for col in df.columns:
        if col == candidate_col:
            continue 
        if df[col].isna().all():
            continue
        if df[col].notna().sum() / len(df) < 0.6:
            continue
        if df[col].nunique(dropna=True) < 2:
            continue
        if df[col].value_counts(normalize=True, dropna=True).max() > 0.95:
            continue
        try:
            group_unique_counts = grouped[col].nunique()
            contextual_groups = (group_unique_counts == 1).sum()
            total_groups_with_data = (grouped[col].count() > 0).sum()
            
            if total_groups_with_data > 0:
                contextual_ratio = contextual_groups / total_groups_with_data
                
                if contextual_ratio >= 0.999:
                    contextual_count += 1
        except:
            continue
    
    return contextual_count


def score_candidate_key(
    df: pd.DataFrame, 
    candidate: str, 
    column_type_map: dict, 
    cramer_threshold: float,
    use_statistical_scoring: bool,
    fd_confidence_threshold: float
) -> dict:
    print(f"[INFO] Scoring candidate: {candidate}")
    
    contextuals = []
    
    try:
        grouped = df.groupby(candidate)
    except Exception as e:
        print(f"[ERROR] Cannot group by {candidate}: {e}")
        return None
    
    for col in df.columns:
        if col == candidate:
            continue
        if df[col].isna().all():
            continue
            
        non_null_ratio = df[col].notna().sum() / len(df)
        if non_null_ratio < 0.6:  
            continue
        if df[col].nunique(dropna=True) < 2:
            continue
        if df[col].value_counts(normalize=True, dropna=True).max() > 0.95: 
            continue
            
        try:
            group_unique_counts = grouped[col].nunique()
            contextual_groups = (group_unique_counts == 1).sum()
            total_groups_with_data = (grouped[col].count() > 0).sum()
            
            if total_groups_with_data > 0:
                contextual_ratio = contextual_groups / total_groups_with_data
                
                if contextual_ratio >= 0.999 and df[col].nunique(dropna=True) > 1:
                    contextuals.append(col)
                    print(f"   {col}: {contextual_ratio:.3f} contextual ratio")
                    
        except Exception as e:
            print(f"   {col}: Error - {e}")
            continue
    
    if not contextuals:
        print(f"[WARN] No contextual columns found for {candidate}")
        return None
    
    print(f"[SUCCESS] Found {len(contextuals)} contextual columns: {contextuals}")
    
    scores = {
        'contextual_count': len(contextuals),
        'cramers_v_scores': [],
        'functional_dependency_scores': [],
        'hierarchy_strength': 0.0
    }
    
    if use_statistical_scoring:
        
        categorical_contextuals = []
        for col in contextuals:
            if column_type_map:
                col_type = column_type_map.get(col)

                if col_type not in {"numerical", "timestamp"}:
                    x, y = df[candidate].astype(str), df[col].astype(str)

                else:
                    binned = bin_numerical_column(df[col])
                    if binned is None:
                        continue
                    x, y = df[candidate].astype(str).loc[binned.index], binned.astype(str)

                try:
                    cramer_val = cramers_v(x, y)
                    scores['cramers_v_scores'].append({
                        'column': col,
                        'cramers_v': cramer_val
                    })
                    if cramer_val >= cramer_threshold:
                        categorical_contextuals.append(col)
                except Exception as e:
                    print(f"[WARN] Cramér's V failed for {candidate}->{col}: {e}")
        
        for col in contextuals:
            try:
                confidence, support = check_functional_dependency_strength(df, candidate, col)
                scores['functional_dependency_scores'].append({
                    'column': col,
                    'confidence': confidence,
                    'support': support,
                    'strength': confidence * support
                })
            except Exception as e:
                print(f"[WARN] FD analysis failed for {candidate}->{col}: {e}")
        
        scores['hierarchy_strength'] = calculate_hierarchy_strength(df, candidate)
        
        if categorical_contextuals and len(categorical_contextuals) >= len(contextuals) * 0.5:
            contextuals = categorical_contextuals
        
        strong_fds = [fd for fd in scores['functional_dependency_scores'] 
                     if fd['confidence'] >= 0.9]  
        if strong_fds and len(strong_fds) >= len(contextuals) * 0.5:
            fd_columns = [fd['column'] for fd in strong_fds]
            contextuals = list(set(fd_columns))
    
    composite_score = calculate_composite_score(scores, len(contextuals))
    evidence = generate_evidence_summary(scores, cramer_threshold)
    
    return {
        'key': candidate,
        'contextuals': contextuals,
        'composite_score': composite_score,
        'detailed_scores': scores,
        'evidence': evidence
    }


def check_functional_dependency_strength(df: pd.DataFrame, det_col: str, dep_col: str) -> tuple[float, float]:
    try:
        clean_data = df[[det_col, dep_col]].dropna()
        
        if len(clean_data) == 0:
            return 0.0, 0.0
        
        grouped = clean_data.groupby(det_col)[dep_col].nunique()
        
        total_groups = len(grouped)
        unique_groups = (grouped == 1).sum()
        confidence = unique_groups / total_groups if total_groups > 0 else 0.0
        
        supporting_data = clean_data.groupby(det_col).size()
        support_count = supporting_data[grouped == 1].sum() if len(supporting_data[grouped == 1]) > 0 else 0
        support = support_count / len(clean_data)
        
        return confidence, support
        
    except Exception as e:
        print(f"[WARN] Error checking FD {det_col} -> {dep_col}: {e}")
        return 0.0, 0.0


def calculate_hierarchy_strength(df: pd.DataFrame, parent_col: str) -> float:
    try:
        group_sizes = df.groupby(parent_col).size()
        
        singleton_ratio = (group_sizes == 1).mean()
        size_cv = group_sizes.std() / group_sizes.mean() if group_sizes.mean() > 0 else float('inf')
        
        hierarchy_score = (1 - singleton_ratio) * (1 / (1 + size_cv))
        
        return hierarchy_score
        
    except:
        return 0.0


def calculate_composite_score(scores: dict, contextual_count: int) -> float:
    
    base_score = min(contextual_count / 10, 1.0) 
    cramers_bonus = 0.0
    if scores['cramers_v_scores']:
        avg_cramers = np.mean([s['cramers_v'] for s in scores['cramers_v_scores']])
        cramers_bonus = avg_cramers * 0.3 
    
    fd_bonus = 0.0
    if scores['functional_dependency_scores']:
        avg_fd_strength = np.mean([s['strength'] for s in scores['functional_dependency_scores']])
        fd_bonus = avg_fd_strength * 0.4 
    
    hierarchy_bonus = scores['hierarchy_strength'] * 0.3
    
    composite_score = base_score + cramers_bonus + fd_bonus + hierarchy_bonus
    
    return min(composite_score, 2.0)  # Cap at 2.0


def generate_evidence_summary(scores: dict, cramer_threshold: float) -> str:
    evidence_parts = []
    
    # Contextual columns
    evidence_parts.append(f"{scores['contextual_count']} contextual columns")
    
    # Cramér's V evidence
    strong_cramers = [s for s in scores['cramers_v_scores'] if s['cramers_v'] >= cramer_threshold]
    if strong_cramers:
        avg_cramers = np.mean([s['cramers_v'] for s in strong_cramers])
        evidence_parts.append(f"{len(strong_cramers)} strong associations (avg Cramér's V: {avg_cramers:.3f})")
    
    # FD evidence
    strong_fds = [s for s in scores['functional_dependency_scores'] if s['confidence'] >= 0.9]
    if strong_fds:
        evidence_parts.append(f"{len(strong_fds)} strong functional dependencies")
    
    # Hierarchy evidence
    if scores['hierarchy_strength'] >= 0.5:
        evidence_parts.append(f"good hierarchy (strength: {scores['hierarchy_strength']:.3f})")
    
    return "; ".join(evidence_parts)


# Updated cramers_v function with better error handling
def cramers_v(x, y):
    try:
        x_clean = x.astype(str)
        y_clean = y.astype(str)
        contingency_table = pd.crosstab(x_clean, y_clean)
        
        if contingency_table.empty or contingency_table.shape[0] <= 1 or contingency_table.shape[1] <= 1:
            return 0.0
        
        chi2 = chi2_contingency(contingency_table, correction=False)[0]
        n = contingency_table.sum().sum()
        
        if n == 0:
            return 0.0
        
        phi2 = chi2 / n
        r, k = contingency_table.shape
        
        phi2corr = max(0, phi2 - ((k-1)*(r-1))/(n-1))
        rcorr = r - ((r-1)**2)/(n-1)
        kcorr = k - ((k-1)**2)/(n-1)
        
        denominator = min((kcorr-1), (rcorr-1))
        if denominator <= 0:
            return 0.0
        
        return np.sqrt(phi2corr / denominator)
        
    except Exception as e:
        print(f"[WARN] Error calculating Cramér's V: {e}")
        return 0.0


def compare_original_vs_enhanced(df: pd.DataFrame, column_type_map: dict = None):
    
    print(" Comparing Original vs Enhanced Methods")
    print("=" * 50)
    
    # Original method
    try:
        orig_key, orig_contextuals = infer_best_candidate_key_semantic(
            df, column_type_map, cramer_threshold=0.1
        )
        print(f"\n Original Method:")
        print(f"  Key: {orig_key}")
        print(f"  Contextuals: {len(orig_contextuals)} columns")
        print(f"  Contextuals: {orig_contextuals}")
    except Exception as e:
        print(f" Original method failed: {e}")
        orig_key, orig_contextuals = None, []
    
    # Enhanced method
    try:
        enh_key, enh_contextuals = enhanced_infer_best_candidate_key_semantic(
            df, column_type_map, cramer_threshold=0.3, use_statistical_scoring=True
        )
        print(f"\n Enhanced Method:")
        print(f"  Key: {enh_key}")
        print(f"  Contextuals: {len(enh_contextuals)} columns")
        print(f"  Contextuals: {enh_contextuals}")
    except Exception as e:
        print(f" Enhanced method failed: {e}")
        enh_key, enh_contextuals = None, []
    
    print(f"\n Comparison:")
    if orig_key and enh_key:
        if orig_key == enh_key:
            print(f"   Same key selected: {orig_key}")
        else:
            print(f"   Different keys: {orig_key} vs {enh_key}")
        
        print(f"   Contextual columns: {len(orig_contextuals)} vs {len(enh_contextuals)}")
        
        common_contextuals = set(orig_contextuals) & set(enh_contextuals)
        print(f"   Common contextuals: {len(common_contextuals)}")
        
        only_original = set(orig_contextuals) - set(enh_contextuals)
        only_enhanced = set(enh_contextuals) - set(orig_contextuals)
        
        if only_original:
            print(f"   Only in original: {list(only_original)}")
        if only_enhanced:
            print(f"   Only in enhanced: {list(only_enhanced)}")
    
    return {
        'original': {'key': orig_key, 'contextuals': orig_contextuals},
        'enhanced': {'key': enh_key, 'contextuals': enh_contextuals}
    }

