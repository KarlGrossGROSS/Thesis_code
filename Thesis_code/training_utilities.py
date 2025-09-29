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
import sys

def setup_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] Using GPU: {torch.cuda.get_device_name()}")
        print(f"[INFO] GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print(f"[INFO] Available GPU Memory: {torch.cuda.memory_reserved(0) / 1024**3:.1f} GB")

        # Set memory growth and optimization
        torch.cuda.empty_cache()
        if hasattr(torch.backends.cudnn, 'benchmark'):
            torch.backends.cudnn.benchmark = True

        os.environ['CUDA_LAUNCH_BLOCKING'] = '0'  # Enable async GPU operations

    else:
        device = torch.device("cpu")
        print("[WARNING] CUDA not available, using CPU")

    return device

device = setup_device()
print(f"[INFO] Using device: {device}")
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def get_tokenizer(model_name: str):
    print(f"[INFO] Loading tokenizer for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("[INFO] Tokenizer loaded successfully!")
    return tokenizer

class ProgressCallback(TrainerCallback):
    def __init__(self, total_epochs):
        self.total_epochs = total_epochs
        self.pbar = None
        self.current_epoch = 0

    def on_train_begin(self, args, state, control, **kwargs):
        self.pbar = tqdm.tqdm(total=self.total_epochs, desc="[TRAIN] Training Progress",
                             bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} epochs [{elapsed}<{remaining}]")

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.current_epoch = int(state.epoch)
        if self.pbar:
            if torch.cuda.is_available():
                gpu_mem = torch.cuda.memory_allocated() / 1024**3
                self.pbar.set_postfix({
                    'Epoch': f"{self.current_epoch + 1}/{self.total_epochs}",
                    'Loss': f"{float(state.log_history[-1].get('train_loss')):.4f}" if state.log_history and isinstance(state.log_history[-1].get('train_loss'), (float, int)) else "N/A",
                    'GPU_GB': f"{gpu_mem:.1f}"
                })
            else:
                self.pbar.set_postfix({
                    'Epoch': f"{self.current_epoch + 1}/{self.total_epochs}",
                    'Loss': f"{float(state.log_history[-1]['train_loss']):.4f}" if state.log_history and isinstance(state.log_history[-1].get("train_loss"), (float, int)) else "N/A"
                })

    def on_epoch_end(self, args, state, control, **kwargs):
        if self.pbar:
            self.pbar.update(1)
            if state.log_history:
                last_log = state.log_history[-1]
                if torch.cuda.is_available():
                    gpu_mem = torch.cuda.memory_allocated() / 1024**3
                    self.pbar.set_postfix({
                        'Epoch': f"{int(state.epoch)}/{self.total_epochs}",
                        'Loss': f"{float(last_log['train_loss']):.4f}" if isinstance(last_log.get('train_loss'), (float, int)) else "N/A",
                        'LR': f"{float(last_log['learning_rate']):.2e}" if isinstance(last_log.get("learning_rate"), (float, int)) else "N/A",
                        'GPU_GB': f"{gpu_mem:.1f}"
                    })
                else:
                    self.pbar.set_postfix({
                        'Epoch': f"{int(state.epoch)}/{self.total_epochs}",
                        'Loss': f"{float(last_log['train_loss']):.4f}" if isinstance(last_log.get('train_loss'), (float, int)) else "N/A",
                        'LR': f"{float(last_log['learning_rate']):.2e}" if isinstance(last_log.get("learning_rate"), (float, int)) else "N/A"
                    })

    def on_train_end(self, args, state, control, **kwargs):
        if self.pbar:
            self.pbar.close()
        print("[INFO] Training completed!")

def clear_memory():
    if torch.cuda.is_available():
        print(f"[DEBUG] GPU memory before cleanup: {torch.cuda.memory_allocated() / 1024**3:.1f} GB")
        torch.cuda.empty_cache()
        torch.cuda.synchronize() 
        print(f"[DEBUG] GPU memory after cleanup: {torch.cuda.memory_allocated() / 1024**3:.1f} GB")
    gc.collect()

def format_dataframe_rows(
    df: pd.DataFrame,
    model_state: dict,
    float_precision: int = 2,
    verbose: bool = True
) -> tuple[list[str], list[dict]]:

    formatted_rows = []
    skipped_rows = []

    for row_index, row in df.iterrows():
        row_data = row.to_dict()
        try:
            formatted_row = format_tabular_row(row_data, model_state=model_state, float_precision=float_precision)
            formatted_rows.append(formatted_row)

        except ValueError as ve:
            if verbose:
                print(f"[WARN] Skipping Row {row_index} (ValueError): {ve}")
                print(f"Problematic Data: {row_data}")
            skipped_rows.append({"row": row_index, "error": str(ve), "data": row_data})

        except KeyError as ke:
            if verbose:
                print(f"[WARN] Skipping Row {row_index} (KeyError): {ke}")
                print(f"Available Keys: {list(row_data.keys())}")
            skipped_rows.append({"row": row_index, "error": f"Missing key: {ke}", "data": row_data})

        except Exception as e:

            skipped_rows.append({"row": row_index, "error": str(e), "data": row_data})

    return formatted_rows, skipped_rows

def filter_columns_by_type(column_type_map: dict, allowed_types=("cat_col", "ip_col")):
    return [col for col, col_type in column_type_map.items() if col_type in allowed_types]

def infer_candidate_keys(df: pd.DataFrame, max_unique_frac=0.5, min_non_null_ratio=0.8) -> list[str]:
    candidate_keys = []
    for col in df.columns:
        non_null_ratio = df[col].notna().sum() / len(df)
        unique_ratio = df[col].nunique() / len(df)
        if non_null_ratio < min_non_null_ratio:
            continue 
        if unique_ratio >= 0.9:
            continue 
        consistent_columns = 0
        try:
            grouped = df.groupby(col)
            for other_col in df.columns:
                if other_col == col:
                    continue
                max_unique = grouped[other_col].nunique().max()
                if max_unique == 1:
                    consistent_columns += 1
        except Exception:
            continue
        candidate_keys.append({
            "column": col,
            "non_null_ratio": non_null_ratio,
            "unique_ratio": unique_ratio,
            "contextual_columns": consistent_columns
        })
    sorted_keys = sorted(candidate_keys, key=lambda x: (-x["contextual_columns"], x["unique_ratio"]))
    return sorted_keys


def detect_parent_and_contextual_features(df: pd.DataFrame, max_unique_frac: float = 0.3, min_non_null_ratio: float = 0.8) -> tuple[str, list[str]]:
    df.columns = [col.strip().lower() for col in df.columns]
    def is_id_like(name: str) -> bool:
        name = name.strip().lower()
        return any(token in name for token in ["id", "device", "ip", "addr", "host", "source", "user"])

    candidate_ids = []
    for col in df.columns:
        non_null_ratio = df[col].notna().sum() / len(df)
        unique_ratio = df[col].nunique() / len(df)
        if non_null_ratio >= min_non_null_ratio and unique_ratio <= max_unique_frac:
            if is_id_like(col):
                candidate_ids.append(col)
                print(f"Added as candidate ID {col}")
    if not candidate_ids:
        raise ValueError("[ERROR] No suitable parent ID candidates found. Consider adjusting thresholds.")

    best_id = None
    best_contextuals = []
    max_contextuals = 0
    for candidate in candidate_ids:
        contextuals = []
        try:
            for col in df.columns:
                if col == candidate:
                    continue
                if df.groupby(candidate)[col].nunique().max() == 1:
                    contextuals.append(col)
        except Exception:
            continue

        if len(contextuals) > max_contextuals:
            best_id = candidate
            best_contextuals = contextuals
            max_contextuals = len(contextuals)

    if best_id is None:
        raise ValueError("[ERROR] No ID produced valid contextual columns.")

    return best_id, best_contextuals

def get_categorical_columns(df):
    categorical_cols = []
    for col in df.columns:
        if df[col].dtype in ['object', 'category', 'bool']:
            categorical_cols.append(col)
        elif df[col].dtype in ['int64', 'float64']:
            if df[col].nunique() <= 20: 
                categorical_cols.append(col)
    return categorical_cols



def find_highest_associations(df):
    cols = df.columns
    max_associations = {}
    
    for col in cols:
        max_cramer = 0
        best_pair = None
        
        for other_col in cols:
            if col != other_col:
                cramer = cramers_v(df[col], df[other_col])
                if cramer > max_cramer:
                    max_cramer = cramer
                    best_pair = other_col
        
        max_associations[col] = {'best_partner': best_pair, 'cramer_v': max_cramer}
    
    return max_associations

def generate_column_type_map(model_state: dict) -> dict:
    column_type_map = {}

    for col in model_state["columns"]:
        if col in model_state.get("always_missing_cols", []):
            column_type_map[col] = "missing"
        elif col in model_state.get("ip_cols", []):
            column_type_map[col] = "ip"
        elif col in model_state.get("time_cols", []):
            column_type_map[col] = "timestamp"
        elif col in model_state.get("cat_cols", []):
            column_type_map[col] = "categorical"
        elif col in model_state.get("float_cols", []):
            column_type_map[col] = "float"
        elif col in model_state.get("int_cols", []):
            column_type_map[col] = "int"
        elif col in model_state.get("mixed_numeric_cols", []):
            column_type_map[col] = "mixed_numeric"


        else:
            column_type_map[col] = "unknown"

    return column_type_map


def filter_columns_by_type(column_type_map: dict, allowed_types=("cat", "ip", "proto")):
    return [col for col, t in column_type_map.items() if t in allowed_types]

def format_partial_row(row: pd.Series, cols: list, model_state: dict) -> str:
    pieces = []
    for col in cols:
        val = row[col]
        formatted_val = format_value(val)
        pieces.append(f"{col}: {formatted_val}")
    return " | ".join(pieces)

def cramers_v(x, y):
    confusion_matrix = pd.crosstab(x, y)
    if confusion_matrix.empty or confusion_matrix.shape[0] == 1 or confusion_matrix.shape[1] == 1:
        return 0.0
    chi2 = chi2_contingency(confusion_matrix, correction=False)[0]
    n = confusion_matrix.sum().sum()
    return np.sqrt(chi2 / (n * (min(confusion_matrix.shape) - 1)))



def build_cross_table_training_data(
    data: pd.DataFrame,
    id_column: tp.Union[str, list[str]],
    contextual_columns: list[str],
    sampling_strategy: str = "None"
) -> pd.DataFrame:
    if isinstance(id_column, str):
        id_columns = [id_column]
    else:
        id_columns = id_column

    print(f"[INFO] Building cross-table training data using parent ID(s): {id_columns}")

    parent_df = data[id_columns + contextual_columns].drop_duplicates(subset=id_columns).set_index(id_columns)
    print("Parent Table (first 10 rows):")
    print(parent_df.head(10).reset_index())
    print(f"[INFO] Parent table shape: {parent_df.shape}")

    child_columns = [col for col in data.columns if col not in contextual_columns and col not in id_columns]
    child_df = data[id_columns + child_columns]
    print("Chuld Table (first 10 rows):")
    print(child_df.head(10).reset_index())
    print(f"[INFO] Child table shape: {child_df.shape}")
    merged_df = child_df.set_index(id_columns).join(parent_df, how="left").reset_index()
    print(f"[INFO] Merged training table shape: {merged_df.shape}\n")
    print("\nMerged Table (first 10 rows):")
    print(merged_df.head(10).reset_index(drop=True))
    print(f"[INFO] Merged table columns: {merged_df.columns.tolist()}")
    print(f"[INFO] amount of columns:\n{len(merged_df.columns.tolist())}\n")
    missing_cols = missing_cols = [col for col in data.columns if col not in merged_df.columns]
    extra_cols = [col for col in merged_df.columns if col not in data.columns]


    print(f"\n[INFO] Missing columns after merge: {missing_cols}\n")

    print(f"\n[INFO] Extra columns after merge: {extra_cols}\n")

    if sampling_strategy == "bootstrap":
        print("[INFO] Applying bootstrap sampling for independent features...")
        merged_df = apply_bootstrap_sampling(merged_df, id_columns)

    return merged_df




def apply_bootstrap_sampling(df: pd.DataFrame, id_column: tp.Union[str, list[str]]) -> pd.DataFrame:
    if isinstance(id_column, str):
        id_columns = [id_column]
    else:
        id_columns = id_column

    bootstrap_columns = [col for col in df.columns if col not in id_columns]
    grouped = df.groupby(id_columns, dropna=False)

    new_rows = []
    total_rows = len(df)
    processed = 0
    start_time = time.time()
    print(f"[INFO] Starting bootstrap sampling on {total_rows} rows across {len(grouped)} groups...")

    for group_id, group in grouped:
        pool = group[bootstrap_columns]
        for _, _ in group.iterrows():
            boot_row = {
                col: random.choice(pool[col].dropna().tolist())
                for col in bootstrap_columns
            }
            if isinstance(group_id, tuple):
                for idx, col in zip(group_id, id_columns):
                    boot_row[col] = idx
            else:
                boot_row[id_columns[0]] = group_id

            new_rows.append(boot_row)
            processed += 1

            if processed % 10000 == 0:
                elapsed = time.time() - start_time
                print(f"[PROGRESS] {processed}/{total_rows} rows done — {elapsed:.1f}s elapsed")

    boot_df = pd.DataFrame(new_rows)
    total_time = time.time() - start_time
    print(f"[INFO] Bootstrap sampling finished in {total_time:.2f} seconds.")
    return boot_df


class CausalLMDataCollator:
    def __init__(self, tokenizer, **kwargs):
        self.tokenizer = tokenizer
        self.base_collator = DataCollatorWithPadding(tokenizer, **kwargs)

    def __call__(self, features):
        batch = self.base_collator(features)
        batch["labels"] = batch["input_ids"].clone()

        return batch
