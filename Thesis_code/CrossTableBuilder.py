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
from typing import Dict, List, Tuple, Optional
import networkx as nx

@dataclass
class RelationshipStrength:
    col1: str
    col2: str
    strength: float
    relationship_type: str  
    direction: str '

class EnhancedCrossTableBuilder:
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.relationships = []
        self.cramers_v_matrix = None
        self.functional_dependencies = []
        
    def cramers_v(self, x: pd.Series, y: pd.Series) -> float:
        try:
            contingency_table = pd.crosstab(x, y)
            
            if contingency_table.empty or contingency_table.shape[0] <= 1 or contingency_table.shape[1] <= 1:
                return 0.0
            
            chi2 = chi2_contingency(contingency_table, correction=False)[0]
            n = contingency_table.sum().sum()
            
            phi2 = chi2 / n
            r, k = contingency_table.shape
            
            phi2corr = max(0, phi2 - ((k-1)*(r-1))/(n-1))
            rcorr = r - ((r-1)**2)/(n-1)
            kcorr = k - ((k-1)**2)/(n-1)
            
            if min((kcorr-1), (rcorr-1)) <= 0:
                return 0.0
            
            return np.sqrt(phi2corr / min((kcorr-1), (rcorr-1)))
            
        except Exception as e:
            print(f"[WARN] Error calculating Cramér's V for {x.name} vs {y.name}: {e}")
            return 0.0
    
    def analyze_all_relationships(self) -> Dict[str, pd.DataFrame]:
        print("[INFO] Analyzing relationships between all columns...")
        
        categorical_cols = self.df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        analysis_results = {}
        
        if len(categorical_cols) >= 2:
            print(f"[INFO] Computing Cramér's V for {len(categorical_cols)} categorical columns...")
            cramers_matrix = self._compute_cramers_v_matrix(categorical_cols)
            analysis_results['cramers_v'] = cramers_matrix
            self.cramers_v_matrix = cramers_matrix
        
        print("[INFO] Detecting functional dependencies...")
        functional_deps = self._detect_functional_dependencies()
        analysis_results['functional_dependencies'] = functional_deps
        self.functional_dependencies = functional_deps
        
        print("[INFO] Detecting hierarchical relationships...")
        hierarchical_rels = self._detect_hierarchical_relationships()
        analysis_results['hierarchical_relationships'] = hierarchical_rels
        
        return analysis_results
    
    def _compute_cramers_v_matrix(self, categorical_cols: List[str]) -> pd.DataFrame:
        
        cramers_matrix = pd.DataFrame(
            index=categorical_cols, 
            columns=categorical_cols, 
            dtype=float
        )
        
        np.fill_diagonal(cramers_matrix.values, 1.0)
        
        for i, col1 in enumerate(categorical_cols):
            for j, col2 in enumerate(categorical_cols):
                if i < j:
                    cramers_val = self.cramers_v(self.df[col1], self.df[col2])
                    cramers_matrix.loc[col1, col2] = cramers_val
                    cramers_matrix.loc[col2, col1] = cramers_val
        
        return cramers_matrix
    
    def _detect_functional_dependencies(self) -> List[Dict]:        
        functional_deps = []
        
        for det_col in self.df.columns:
            for dep_col in self.df.columns:
                if det_col != dep_col:
                    confidence, support = self._check_functional_dependency(det_col, dep_col)
                    
                    if confidence >= 0.95 and support >= 0.1:
                        functional_deps.append({
                            'determinant': det_col,
                            'dependent': dep_col,
                            'confidence': confidence,
                            'support': support,
                            'strength': confidence * support
                        })
        
        functional_deps.sort(key=lambda x: x['strength'], reverse=True)
        return functional_deps
    
    def _check_functional_dependency(self, det_col: str, dep_col: str) -> Tuple[float, float]:
        try:
            clean_data = self.df[[det_col, dep_col]].dropna()
            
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
    
    def _detect_hierarchical_relationships(self) -> List[Dict]:
        
        hierarchical_rels = []
        
        for parent_col in self.df.columns:
            for child_col in self.df.columns:
                if parent_col != child_col:
                    hierarchy_strength = self._measure_hierarchy_strength(parent_col, child_col)
                    
                    if hierarchy_strength >= 0.8:
                        hierarchical_rels.append({
                            'parent': parent_col,
                            'child': child_col,
                            'hierarchy_strength': hierarchy_strength,
                            'relationship_type': 'hierarchical'
                        })
        
        return hierarchical_rels
    
    def _measure_hierarchy_strength(self, parent_col: str, child_col: str) -> float:
        try:
            grouped = self.df.groupby(parent_col)[child_col].nunique()
            
            max_children = grouped.max()
            avg_children = grouped.mean()
            
            if max_children <= 1:
                return 1.0
            elif max_children <= 5 and avg_children <= 2:
                return 0.8
            elif max_children <= 10 and avg_children <= 5:
                return 0.6
            else:
                return 0.0
                
        except Exception:
            return 0.0
    
    def build_enhanced_cross_table(self, 
                                 cramers_threshold: float = 0.3,
                                 fd_threshold: float = 0.9) -> Tuple[pd.DataFrame, Dict]:
        print("[Building enhanced cross-table with statistical optimization")
        
        analysis_results = self.analyze_all_relationships()
        
        best_parent_child = self._find_optimal_parent_child_structure(
            analysis_results, cramers_threshold, fd_threshold
        )
        
        if not best_parent_child:
            print("No strong parent-child relationships found, using fallback")
            return self._fallback_cross_table()
        
        print(f"Optimal parent-child structure: {best_parent_child}")
        
        enhanced_table = self._construct_enhanced_cross_table(best_parent_child)
        
        return enhanced_table, analysis_results
    
    def _find_optimal_parent_child_structure(self, 
                                           analysis_results: Dict,
                                           cramers_threshold: float,
                                           fd_threshold: float) -> Optional[Dict]:
        
        candidates = []
        
        for fd in analysis_results.get('functional_dependencies', []):
            if fd['confidence'] >= fd_threshold:
                candidates.append({
                    'parent': fd['determinant'],
                    'child': fd['dependent'],
                    'score': fd['strength'],
                    'evidence': f"FD: {fd['confidence']:.3f} confidence"
                })
        
        if 'cramers_v' in analysis_results:
            cramers_matrix = analysis_results['cramers_v']
            
            for parent in cramers_matrix.index:
                for child in cramers_matrix.columns:
                    if parent != child:
                        cramers_val = cramers_matrix.loc[parent, child]
                        
                        if cramers_val >= cramers_threshold:
                            hierarchy_strength = self._measure_hierarchy_strength(parent, child)
                            
                            if hierarchy_strength >= 0.6:
                                candidates.append({
                                    'parent': parent,
                                    'child': child,
                                    'score': cramers_val * hierarchy_strength,
                                    'evidence': f"Cramér's V: {cramers_val:.3f}, Hierarchy: {hierarchy_strength:.3f}"
                                })
        
        if not candidates:
            return None
        
        best_candidate = max(candidates, key=lambda x: x['score'])
        
        all_children = set()
        for candidate in candidates:
            if candidate['parent'] == best_candidate['parent']:
                all_children.add(candidate['child'])
        
        return {
            'parent_column': best_candidate['parent'],
            'child_columns': list(all_children),
            'score': best_candidate['score'],
            'evidence': best_candidate['evidence']
        }
    
    def _construct_enhanced_cross_table(self, parent_child_structure: Dict) -> pd.DataFrame:
        
        parent_col = parent_child_structure['parent_column']
        child_cols = parent_child_structure['child_columns']
        
        contextual_cols = []
        
        for col in self.df.columns:
            if col != parent_col and col not in child_cols:
                consistency = self._check_consistency_within_groups(parent_col, col)
                if consistency >= 0.95:
                    contextual_cols.append(col)
        
        parent_table_cols = [parent_col] + contextual_cols
        parent_df = self.df[parent_table_cols].drop_duplicates(subset=[parent_col])
        
        child_table_cols = [parent_col] + [col for col in self.df.columns if col not in contextual_cols and col != parent_col]
        child_df = self.df[child_table_cols]
        
        enhanced_table = child_df.merge(parent_df, on=parent_col, how='left')
        
        print(f"[INFO] Enhanced cross-table created:")
        print(f"  - Parent column: {parent_col}")
        print(f"  - Contextual columns: {contextual_cols}")
        print(f"  - Child columns: {len(child_table_cols) - 1}")
        print(f"  - Final shape: {enhanced_table.shape}")
        
        return enhanced_table
    
    def _check_consistency_within_groups(self, group_col: str, target_col: str) -> float:
        try:
            grouped = self.df.groupby(group_col)[target_col].nunique()
            consistent_groups = (grouped == 1).sum()
            total_groups = len(grouped)
            
            return consistent_groups / total_groups if total_groups > 0 else 0.0
        except:
            return 0.0
    
    def _fallback_cross_table(self) -> Tuple[pd.DataFrame, Dict]:
        print("[INFO] Using fallback cross-table construction...")
        return self.df, {}
    
    def print_relationship_summary(self, analysis_results: Dict):

        
        fds = analysis_results.get('functional_dependencies', [])
        if fds:
            print(f"\nFunctional Dependencies ({len(fds)} found):")
            for i, fd in enumerate(fds[:5]):
                print(f"  {i+1}. {fd['determinant']} → {fd['dependent']} "
                      f"(conf: {fd['confidence']:.3f}, sup: {fd['support']:.3f})")
        
        if 'cramers_v' in analysis_results:
            cramers = analysis_results['cramers_v']
            high_associations = []
            
            for col1 in cramers.index:
                for col2 in cramers.columns:
                    if col1 < col2:
                        val = cramers.loc[col1, col2]
                        if val >= 0.5:
                            high_associations.append((col1, col2, val))
            
            high_associations.sort(key=lambda x: x[2], reverse=True)
            
            if high_associations:
                print(f"\n🏷️ High Categorical Associations ({len(high_associations)} found):")
                for i, (col1, col2, val) in enumerate(high_associations[:5]):
                    print(f"  {i+1}. {col1} ↔ {col2} (Cramér's V: {val:.3f})")

def enhanced_infer_best_candidate_key_semantic(
    df: pd.DataFrame, 
    column_type_map: dict = None, 
    cramer_threshold=0.3,
    use_statistical_scoring=True,
    fd_confidence_threshold=0.95
) -> tuple[str, list[str]]:
    
    print("[INFO] Starting enhanced candidate key inference...")
    
    key_patterns = ["id", "rank", "index", "session", "seq", "autoid", "record", "flow"]
    
    key_candidates = []
    for col in df.columns:
        if any(pat in col.lower() for pat in key_patterns):
            unique_ratio = df[col].nunique() / len(df)
            non_null = df[col].notna().sum() / len(df)
            if unique_ratio < 0.9 and non_null > 0.8:
                key_candidates.append(col)

    if not key_candidates:
        print("[WARN] No semantic key candidates found")
        return df.columns[0], []

    print(f"[INFO] Key candidates: {key_candidates}")

    best_candidate = None
    best_score = 0
    best_contextuals = []
    
    for candidate in key_candidates:
        contextuals = []
        grouped = df.groupby(candidate)
        
        for col in df.columns:
            if col == candidate:
                continue
            try:
                if grouped[col].nunique().max() == 1:
                    contextuals.append(col)
            except:
                continue
        
        if len(contextuals) > best_score:
            best_score = len(contextuals)
            best_candidate = candidate
            best_contextuals = contextuals
    
    print(f"[INFO] Best candidate key: {best_candidate}")
    print(f"[INFO] Contextual columns: {len(best_contextuals)}")
    
    return best_candidate, best_contextuals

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

def build_combined_enhanced_cross_table(
    file_path: str,
    model_state: dict,
    method: str = "both"
) -> pd.DataFrame:

    # Load data
    data = pd.read_excel(file_path)
    data.columns = [str(col).strip() for col in data.columns]
    print(f"Loaded dataset: {data.shape}")
    
    column_type_map = generate_column_type_map(model_state)
    
    results = {}
    
    print("\n[METHOD 1] Enhanced Statistical Analysis")
    try:
        builder = EnhancedCrossTableBuilder(data)
        enhanced_table, analysis_results = builder.build_enhanced_cross_table(
            cramers_threshold=0.3,
            fd_threshold=0.9
        )
        
        builder.print_relationship_summary(analysis_results)
        
        results['statistical'] = {
            'table': enhanced_table,
            'analysis': analysis_results,
            'method': 'Statistical Analysis'
        }
        
        print(f"Statistical method produced table: {enhanced_table.shape}")
        
    except Exception as e:
        print(f"Statistical method failed: {e}")
        results['statistical'] = None
    
    print("\n[Enhanced Semantic Analysis")
    try:
        id_column, contextual_columns = enhanced_infer_best_candidate_key_semantic(
            data, 
            column_type_map=column_type_map,
            cramer_threshold=0.3,
            use_statistical_scoring=True
        )
        
        parent_df = data[[id_column] + contextual_columns].drop_duplicates(subset=id_column)
        child_columns = [col for col in data.columns if col not in contextual_columns and col != id_column]
        child_df = data[[id_column] + child_columns]
        
        semantic_table = child_df.merge(parent_df, on=id_column, how='left')
        
        results['semantic'] = {
            'table': semantic_table,
            'id_column': id_column,
            'contextual_columns': contextual_columns,
            'method': 'Semantic Analysis'
        }
        
        print(f"method produced table: {semantic_table.shape}")
        print(f"Parent: {id_column}")
        print(f"Contextuals: {len(contextual_columns)}")
        
    except Exception as e:
        print(f"failed: {e}")
        results['semantic'] = None
    
    print("\nMethod Comparison")
    
    if results['statistical'] and results['semantic']:
        print("Both methods succeeded!")
        
        stat_table = results['statistical']['table']
        sem_table = results['semantic']['table']
        
        print(f"Statistical table: {stat_table.shape}")
        print(f"Semantic table: {sem_table.shape}")
        
        # Choose based on your preference or create a hybrid
        if method == "statistical":
            chosen_table = stat_table
            chosen_method = "Statistical"
        elif method == "semantic":
            chosen_table = sem_table
            chosen_method = "Semantic"
        else:  # "both" or default
            if stat_table.shape[1] >= sem_table.shape[1]:
                chosen_table = stat_table
                chosen_method = "Statistical (more columns)"
            else:
                chosen_table = sem_table
                chosen_method = "Semantic (more columns)"
        
        print(f"🏆 Chosen method: {chosen_method}")
        
    elif results['statistical']:
        chosen_table = results['statistical']['table']
        chosen_method = "Statistical (only working method)"
        print("Using statistical method (semantic failed)")
        
    elif results['semantic']:
        chosen_table = results['semantic']['table']
        chosen_method = "Semantic (only working method)"
        print("Using semantic method (statistical failed)")
        
    else:
        print("Both methods failed, returning original data")
        chosen_table = data
        chosen_method = "Original data (fallback)"
    
    print(f"\nFinal enhanced cross-table: {chosen_table.shape}")
    print(f"Method used: {chosen_method}")
    
    return chosen_table, results

def print_enhanced_table_analysis(table: pd.DataFrame, results: dict):
    

    
    
    for i, col in enumerate(table.columns, 1):
        unique_vals = table[col].nunique()
        null_count = table[col].isnull().sum()
        print(f"  {i:2d}. {col:25} | {unique_vals:6} unique | {null_count:4} nulls")
    
    print(table.head())
    
    print(table.dtypes)
    
    print(f"\nMemory Usage: {table.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Show method-specific information
    if 'statistical' in results and results['statistical']:
        print(f"\nStatistical Analysis Results Available")
        if 'analysis' in results['statistical']:
            analysis = results['statistical']['analysis']
            fds = analysis.get('functional_dependencies', [])
            if fds:
                print(f"   - {len(fds)} functional dependencies detected")
    
    if 'semantic' in results and results['semantic']:
        print(f"\nSemantic Analysis Results Available")
        print(f"   - Parent column: {results['semantic'].get('id_column', 'N/A')}")
        print(f"   - Contextual columns: {len(results['semantic'].get('contextual_columns', []))}")

# Your existing model initialization code
def initialize_model(
        llm: str,
        directory: str = "trainer",
        epochs: int = 10,
        batch_size: int = 4,
        finetuning: str = "",
        **train_kwargs
) -> dict:
    print(f"[INFO] Initializing model: {llm}")

    model_state = {
        "llm": llm,
        "directory": directory,
        "epochs": epochs,
        "batch_size": batch_size,
        "train_hyperparameters": train_kwargs,
        "columns": None,
        "num_cols": None,
        "cat_cols": None,
        "ip_cols": None,
        "time_cols": None,
        "conditional_col": None,
        "conditional_col_dist": None,
    }

    return model_state

def generate_column_type_map(model_state: dict) -> dict:
    column_type_map = {}
    for col in model_state["columns"]:
        if col in model_state.get("ip_cols", []):
            column_type_map[col] = "ip"
        elif col in model_state.get("time_cols", []):
            column_type_map[col] = "timestamp"
        elif col in model_state.get("cat_cols", []):
            column_type_map[col] = "cat"
        elif col in model_state.get("num_cols", []):
            column_type_map[col] = "numerical"
        else:
            column_type_map[col] = "unknown"
    return column_type_map

if __name__ == "__main__":
    
    file_path = "SYNFlood1_clean.xlsx"
    
    model_state = {
        "llm": "gpt2",
        "directory": "TEST_trainer-22",
        "epochs": 25,
        "batch_size": 16,
        "columns": None,
        "num_cols": None,
        "cat_cols": None,
        "ip_cols": None,
        "time_cols": None,
        "conditional_col": None,
        "conditional_col_dist": None,
    }
    
    data = pd.read_excel(file_path)
    data.columns = [str(col).strip() for col in data.columns]
    
    categorical_cols = data.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_cols = data.select_dtypes(include=["int64", "float64"]).columns.tolist()
    
    model_state["columns"] = data.columns.tolist()
    model_state["cat_cols"] = categorical_cols
    model_state["ip_cols"] = [col for col in categorical_cols if data[col].apply(lambda x: bool(re.match(r'^(\d{1,3}\.){3}\d{1,3}$', str(x)))).any()]
    model_state["time_cols"] = []  # Simplified
    model_state["num_cols"] = numeric_cols
    

    enhanced_table, results = build_combined_enhanced_cross_table(
        file_path=file_path,
        model_state=model_state,
        method="both"
    )
    
    print_enhanced_table_analysis(enhanced_table, results)
    
    enhanced_table.to_csv("enhanced_cross_table_output.csv", index=False)
    enhanced_table.to_excel("enhanced_cross_table_output.xlsx", index=False)
    print(f"\n Enhanced cross-table saved to enhanced_cross_table_output.csv and .xlsx")
    
