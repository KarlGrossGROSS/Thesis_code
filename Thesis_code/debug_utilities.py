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
from validation_utilities import *

def diagnose_sample_format(text: str) -> dict:
    text = text.replace("<start>", "").replace("<end>", "").strip()
    parts = [p.strip() for p in text.split(",")]
    
    diagnosis = {
        'total_parts': len(parts),
        'parsed_fields': [],
        'invalid_parts': [],
        'ip_tagged_fields': [],
        'numeric_fields_with_ip_tags': []
    }
    
    for part in parts:
        match = re.match(r"(.+?) \((.+?)\) is (.+)", part)
        if match:
            col_name, dtype, value = match.groups()
            col_name = col_name.strip()
            
            diagnosis['parsed_fields'].append({
                'column': col_name,
                'dtype': dtype,
                'value': value[:50] + '...' if len(value) > 50 else value
            })
            
            if value.startswith('<ip>'):
                diagnosis['ip_tagged_fields'].append(col_name)
                
                ip_value = value[4:-5]
                if dtype == 'ip' and ip_value.isdigit():
                    diagnosis['numeric_fields_with_ip_tags'].append({
                        'column': col_name,
                        'value': ip_value,
                        'dtype': dtype
                    })
        else:
            diagnosis['invalid_parts'].append(part[:100])
    
    return diagnosis

def debug_column_classification(df: pd.DataFrame, columns_info: dict = None):
    print("\n=== COLUMN CLASSIFICATION DEBUG ===")
    
    if columns_info is None:
        columns_info = classify_columns_smart(df)
    

    
    print("\nNUMERIC COLUMNS:")
    for col in columns_info['num_cols']:
        sample_vals = df[col].dropna().head(3).tolist()
        print(f"  - {col}: {sample_vals}")
    
    print("\nCATEGORICAL COLUMNS:")
    for col in columns_info['cat_cols']:
        sample_vals = df[col].dropna().head(3).tolist()
        print(f"  - {col}: {sample_vals}")
    
    print("\nSPECIAL COLUMNS:")
    for col in columns_info['special_cols']:
        sample_vals = df[col].dropna().head(3).tolist()
        print(f"  - {col}: {sample_vals}")
    
    ip_cols = detect_ip_columns(df)
    print(f"\nDETECTED IP COLUMNS: {ip_cols}")
    
    return columns_info


