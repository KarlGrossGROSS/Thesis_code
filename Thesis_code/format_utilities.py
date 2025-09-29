import datetime
import logging
import os
import numpy as np
import pandas as pd
import torch
import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, BitsAndBytesConfig
from transformers.trainer_callback import TrainerCallback
from peft import LoraConfig, peft_model, prepare_model_for_kbit_training, TaskType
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
from dateutil.parser import parse
from typing import Dict, List, Optional

def clean_dataset(file_path: str, delimiter: str = ";", verbose: bool = True) -> tuple[pd.DataFrame, dict, list]:
    data = pd.read_csv(file_path,  sep=r'[;,]')
    original_column_order = data.columns.tolist()
    if verbose:
        print(f"\n[INFO] Loaded data with shape: {data.shape}")
    non_empty_data = data.dropna(axis=1, how='all')
    cleaned_data = non_empty_data.loc[:, non_empty_data.nunique(dropna=False) > 1]
    dropped_columns = {}
    for col in data.columns:
        if col not in cleaned_data.columns:
            col_data = data[col]
            if col_data.isna().all():
                dropped_columns[col] = "missing"
            else:
                unique_vals = col_data.dropna().unique()
                if len(unique_vals) == 1:
                    dropped_columns[col] = unique_vals[0]

    if verbose:
        print(f"\n[INFO] Cleaned data shape: {cleaned_data.shape}")
    return cleaned_data, dropped_columns, original_column_order

def is_timestamp_value(val):
    if pd.isna(val):
        return False
    val = str(val).strip()
    timestamp_patterns = [
        r'^\d{1,2}:\d{2}(\.\d+)?$',  # Matches 36:32.5, 03:05, 0:59.999
        r'^\d{4}-\d{2}-\d{2}',       # ISO date
        r'^\d{2}/\d{2}/\d{4}',       # US-style date
        r'^\d{2}:\d{2}:\d{2}',       # HH:MM:SS
        r'^\d{10}$|^\d{13}$',        # Unix timestamps
    ]
    return any(re.match(p, val) for p in timestamp_patterns)
def check_is_valid_ip(ip_str):
    try:
        ip_str = str(ip_str).strip()
        ipaddress.ip_address(ip_str)
        return True
    except Exception:
        return False

def check_is_valid_timestamp(ts):
    try:
        ts = str(ts).strip()
        datetime.fromisoformat(ts)
        return True
    except Exception:
        return False

def format_value(val: tp.Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "missing"
    val_str = str(val).strip()
    if check_is_valid_ip(str(val).strip()):
        return f"<ip>{val_str}</ip>"
    return str(val).lower() 

def filter_columns_by_type(column_type_map: dict, allowed_types=("cat_col", "ip_col")):
    return [col for col, col_type in column_type_map.items() if col_type in allowed_types]
    
def get_dtype_feature(feat, model_state):
    if feat in model_state["always_missing_cols"]:
        return "always_missing_col"
    elif feat in model_state.get("int_cols", []):
        return "int_col"
    elif feat in model_state.get("float_cols", []):
        return "float_col"
    elif feat in model_state.get("mixed_numeric_cols", []):
        return "mixed_numeric_col" 
    elif feat in model_state["ip_cols"]:
        return "ip_col"
    elif feat in model_state["time_cols"]:
        return "timestamp_col"
    elif feat in model_state["cat_cols"]:
        return "cat_col"
    else:
        return "cat"

def get_dtype(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "unknown"
    elif isinstance(val, bool):
        return "bool"
    elif check_is_valid_ip(val):
        return "ip"
    elif isinstance(val, int):
        return "int"
    elif isinstance(val, float):
        return "int" if val.is_integer() else "float"
    else:
        return "cat"

def format_tabular_row(row: dict, model_state, float_precision: int = None, add_tokens=True, shuffle=True, mask_columns=False) -> str:
    #print(f"\n this is model_state: {model_state}\n")
    keys = list(row.keys())
    if shuffle:
        random.shuffle(keys)
    col_to_mask = model_state.get("conditional_col") if not mask_columns else random.choice(keys)
    parts = []
    conditional_col = model_state.get("conditional_col", None)
    for key in keys:
        val = row[key]
        if key.strip().lower() == "flow id":
            src_ip = row.get("Source IP")
            dst_ip = row.get("Destination IP")
            src_port = row.get("Source Port")
            dst_port = row.get("Destination Port")
            proto = row.get("Protocol")
            if all([src_ip, dst_ip, src_port, dst_port, proto]):
                flow_string = (
                    f"source_ip is <ip> {src_ip} <\ip>, "
                    f"destination_ip is <ip> {dst_ip} <\ip>, "
                    f"source_port is {src_port}, "
                    f"destination_port is {dst_port}, "
                    f"protocol is {proto}"
                )
                parts.append(f"{key} (flow) is <flow> {flow_string}")
                continue
        type_col = get_dtype_feature(key, model_state)  
        dtype = get_dtype(val)

        should_mask = mask_columns and (key == col_to_mask)
        is_missing = (
            should_mask or
            pd.isna(val)
            or val is None
            or (isinstance(val, str) and val.strip().lower() in ["missing", "<missing>", ""])
        )

        if is_missing:
            formatted_val = "<missing>"
        else:
            formatted_val = format_value(val)
        
        parts.append(f"{key} is {formatted_val}")
    row_str = ", ".join(parts)
    if add_tokens:
        row_str = f"<start> {row_str} <end>"
    return row_str


def convert_text_to_tabular_data(text_list: list[str],
    columns: list[str],
    int_cols: list[str],
    float_cols: list[str],
    mixed_numeric_cols: list[str],
    ip_cols: list[str],
    time_cols: list[str],
    cat_cols: list[str],
    always_missing_cols: list[str],
    train_data: pd.DataFrame) -> pd.DataFrame:
    data = []
    for text in text_list:
        text = text.replace("<start>", "").replace("<end>", "").strip()
        row_dict = {}
        parts = [p.strip() for p in text.split(",")]
        for part in parts:
            match = re.match(r"(.+?) is (.+)", part)
            if not match:
                continue
            col_name, raw_value = match.groups()
            col_name = col_name.strip()
            raw_value = raw_value.strip()
            if col_name in always_missing_cols:
                parsed = None
            elif col_name in int_cols or col_name in float_cols or col_name in mixed_numeric_cols:
                numeric_match = re.search(r'-?\d+\.?\d*', raw_value)
                if numeric_match:
                    num_str = numeric_match.group(0)
                    try:
                        float_val = float(num_str)
                        parsed = int(float_val) if float_val.is_integer() else float_val
                    except:
                        parsed = None
                else:
                    parsed = None
            elif col_name in ip_cols:
                ip_match = re.search(r"<ip>(.*?)</ip>", raw_value)
                if ip_match and check_is_valid_ip(ip_match.group(1)):
                    parsed = ip_match.group(1)
                elif check_is_valid_ip(raw_value):
                    parsed = raw_value
                else:
                    parsed = None

            elif col_name in time_cols:
                parsed = raw_value if is_timestamp_value(raw_value) else None

            elif col_name in cat_cols:
                norm_value = raw_value.lower()
                valid_cats = [str(x).lower() for x in train_data[col_name].dropna().unique()]
                matched = next((cat for cat in valid_cats if norm_value == cat or norm_value in cat), None)
                parsed = matched if matched else valid_cats[0] if valid_cats else None
            else:
                parsed = raw_value
            row_dict[col_name] = parsed
        full_row = {col: row_dict.get(col, None) for col in columns}
        data.append(full_row)
    return pd.DataFrame(data)

def analyze_columns(df: pd.DataFrame, model_state: dict) -> dict:
    print("[INFO] Analyzing column types...")
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    float_cols = []
    int_cols = []
    mixed_numeric_cols = []
    for col in numeric_cols:
        col_data = df[col].dropna()
        if col_data.apply(lambda x: isinstance(x, int)).all():
            int_cols.append(col)
        elif col_data.apply(lambda x: isinstance(x, float)).all():
            if col_data.apply(lambda x: x.is_integer()).all():
                int_cols.append(col)  # float values that act like ints
            elif col_data.apply(lambda x: not x.is_integer()).all():
                float_cols.append(col)
            else:
                mixed_numeric_cols.append(col)
        else:
            mixed_numeric_cols.append(col)
    model_state["cat_cols"] = categorical_cols
    model_state["ip_cols"] = [col for col in categorical_cols if df[col].apply(check_is_valid_ip).any()]
    model_state["time_cols"] = [col for col in df.columns if df[col].apply(is_timestamp_value).sum() / len(df[col].dropna()) > 0.7]
    model_state["numeric_cols"] = numeric_cols
    model_state["float_cols"] = float_cols
    model_state["int_cols"] = int_cols
    model_state["mixed_numeric_cols"] = mixed_numeric_cols
    model_state["always_missing_cols"] = [col for col in df.columns if df[col].isna().all()]
    return model_state
