import os
import numpy as np
import pandas as pd
import torch
import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import typing as tp
import re
import pprint
import gc
from sklearn.mixture import BayesianGaussianMixture
import pickle
import pandas as pd
import ipaddress
from generation_utilities import *
from debug_utilities import *
from format_utilities import check_is_valid_ip


def parse_and_validate_value(value_str: str, dtype: str, col_name: str, is_numeric: bool):
    if value_str == "missing":
        return None
    
    try:
        if dtype == 'ip':
            if value_str.startswith('<ip>'):
                ip_value = value_str[4:-5]
                if is_ip_address(ip_value):
                    return ip_value
                else:
                    print(f"[PARSE_ERROR] Invalid IP format in {col_name}: {ip_value}")
                    return None
            else:
                print(f"[PARSE_ERROR] IP value missing tags in {col_name}: {value_str}")
                return None
                
        elif dtype in ['int', 'float']:
            if dtype == 'int':
                return int(float(value_str)) 
            else:
                return float(value_str)
                
        elif dtype == 'bool':
            if value_str.lower() in ['true', '1', 'yes']:
                return True
            elif value_str.lower() in ['false', '0', 'no']:
                return False
            else:
                return bool(value_str)
                
        else: 
            return str(value_str)
            
    except (ValueError, TypeError) as e:
        print(f"[PARSE_ERROR] Failed to parse {col_name} with dtype {dtype}: {value_str} - {e}")
        return None

def current_column_status_check(data: pd.DataFrame, conditional_column: tp.Optional[str] = None, model_state: dict = None):
    if conditional_column is not None and not isinstance(conditional_column, str):
        raise ValueError("WRONG FEATURE NAME")
    if conditional_column and conditional_column not in data.columns:
        raise ValueError       
        ("WRONG FEATURE NAME")
    if model_state is None:
        raise ValueError("model_state is required")
    model_state["conditional_col"] = conditional_column if conditional_column else data.columns[-1]
    model_state["conditional_col_distri"] = calculate_distribution(data, model_state["conditional_col"])


def validate_model_state(model_state: dict) -> bool:
    required_keys = [
        "model", "tokenizer", "train_data", "columns",
        "numeric_cols", "int_cols", "float_cols", "mixed_numeric_cols",
        "cat_cols", "ip_cols", "time_cols", "always_missing_cols"
    ]
    
    missing_keys = [key for key in required_keys if key not in model_state]
    if missing_keys:
        print(f"[ERROR] model_state is missing the following keys: {missing_keys}")
        return False

    if set(model_state["columns"]) - set(model_state["train_data"].columns):
        print("[WARNING] Some `columns` are not found in `train_data` columns.")
    
    return True

def validate_sample_completeness_and_types(text: str, model_state: dict) -> tuple[bool, dict]:
    text = text.replace("<start>", "").replace("<end>", "").strip()
    extracted_data = {}
    parts = [p.strip() for p in text.split(",")]
    print(f"\n[DEBUG] VALIDATING CURRENT SAMPLE: {text}\n")

    diagnosis = diagnose_sample_format(text)
    if diagnosis['numeric_fields_with_ip_tags']:
        print(f"[DIAGNOSIS] Found numeric fields incorrectly tagged as IP:")
        for field in diagnosis['numeric_fields_with_ip_tags']:
            print(f"  - {field['column']}: {field['value']} (dtype: {field['dtype']})")

    columns = model_state.get("columns") or []
    num_cols = model_state.get("num_cols") or []
    ip_cols = model_state.get("ip_cols") or []
    cat_cols = model_state.get("cat_cols") or []
    time_cols = model_state.get("time_cols") or []


    for part in parts:
        match = re.match(r"(.+?) \((.+?)\) is (.+)", part)
        if not match:
            print(f"[PARSE_ERROR] Could not parse segment: {part}")
            continue

        col_name, dtype, value = match.groups()
        col_name = col_name.strip()

        if col_name.startswith("start> "):
            col_name = col_name[7:]

        if col_name in extracted_data:
            print(f"[DUPLICATE] Found duplicate column '{col_name}'")
            return False, {}

        if col_name in num_cols and dtype == "ip" and value.startswith("<ip>") and value.endswith("</ip>"):
            ip_value = value[4:-5]
            if ip_value.replace(".", "").isdigit():
                print(f"[AUTO_CORRECT] Converting misclassified IP to numeric for column '{col_name}'")
                value = ip_value
                dtype = "float" if "." in ip_value else "int"

        if col_name in ip_cols:
            if dtype != "ip_col/ip":
                print(f"[TYPE_ERROR] Column '{col_name}' should be 'ip', got '{dtype}'")
                return False, {}

            if not value.startswith("<ip>") or not value.endswith("</ip>"):
                print(f"[FORMAT_ERROR] IP column '{col_name}' missing <ip> tags")
                return False, {}

            try:
                ip_val = value[4:-5].strip()  
                print(f"[DEBUG] Validating IP value '{ip_val}' for column '{col_name}'")
                if not check_is_valid_ip(ip_val):
                    print(f"[INVALID_IP] Invalid IP in '{col_name}': {ip_val}")
                    return False, {}
            except Exception as e:
                print(f"[ERROR] Failed to extract or validate IP in '{col_name}': {e}")
                return False, {}


        elif col_name in num_cols:
            if dtype not in ["numeric_col/int", "numeric_col/float", "numeric_col/unknown"]:
                print(f"[TYPE_ERROR] Numeric column '{col_name}' should be int/float, got '{dtype}'")
                return False, {}

        elif col_name in cat_cols:
            if dtype not in ["cat_col/cat", "cat_col/str", "cat_col/unknown"]:
                print(f"[TYPE_ERROR] Categorical column '{col_name}' should be 'cat', got '{dtype}'")
                return False, {}

        elif col_name in time_cols:
            if dtype not in ["timestamp_col/cat", "timestamp_col/unknown"]:
                print(f"[TYPE_ERROR] Timestamp column '{col_name}' should be 'timestamp', got '{dtype}'")
                return False, {}

        else:
            if dtype not in ["cat", "bool", "str", "flow"]:
                print(f"[TYPE_ERROR] Column '{col_name}' has unrecognized dtype '{dtype}' and is not tracked in model_state.")
                return False, {}

        extracted_data[col_name] = {
            "value": value,
            "dtype": dtype
        }

    missing_cols = set(columns) - set(extracted_data.keys())
    if missing_cols:
        print(f"[INCOMPLETE] Missing columns: {missing_cols}")
        return False, {}

    extra_cols = set(extracted_data.keys()) - set(columns)
    if extra_cols:
        print(f"[EXTRA] Extra columns found: {extra_cols}")
        return False, {}

    return True, extracted_data
