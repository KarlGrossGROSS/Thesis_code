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
from validation_utilities import*
from debug_utilities import *
from transformers import AutoTokenizer
from format_utilities import format_tabular_row

import hashlib

def clean_dataset(file_path: str, delimiter: str = ";", verbose: bool = True) -> tuple[pd.DataFrame, dict, list]:
    data = pd.read_csv(file_path, delimiter=delimiter)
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

def restore_full_structure(generated_df, original_df, dropped_columns):
    # Add back dropped columns
    for col, default_value in dropped_columns.items():
        generated_df[col] = default_value
    # Reorder to match original
    return generated_df[original_df.columns.tolist()]
def format_ip_columns_auto(df):

    import re
    
    # Detect IP columns
    ip_columns = detect_ip_columns(df)
    
    # Format the dataframe
    formatted_df = df.copy()
    
    for col in ip_columns:
        # Add <ip> tags around valid IP addresses
        formatted_df[col] = formatted_df[col].apply(
            lambda x: f"<ip>{x}</ip>" if pd.notna(x) and check_is_valid_ip(str(x)) else x
        )
    
    return formatted_df, ip_columns


def is_ip_address(value: str) -> bool:
    if not isinstance(value, str):
        return False
    ipv4_pattern = r'^((25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)$'
    ipv6_pattern = r'^([0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}$'
    if re.match(ipv4_pattern, value):
        return True
    elif re.match(ipv6_pattern, value):
        return True
    else:
        return False


def clean_column_names(cols: list[str]) -> list[str]:
    return [str(col).strip() for col in cols]

def extract_columns_from_formatted_row(row_string: str) -> list[str]:
    print(f"\n[DEBUG] Extracting columns from row: {row_string}\n")
    row_string = row_string.replace("<start>", "").replace("<end>", "").strip()
    parts = [p.strip() for p in row_string.split(",")]
    columns = []
    allowed_column_types = {"numeric_col", "timestamp_col", "cat_col", "ip_col", "flow"}
    allowed_value_types = {"int", "float", "cat", "ip", "bool", "missing"}
    for part in parts:
        match = re.match(r"(.+?) \((.+?)\) is (.+?) \((.+?)\)", part)
        if match:
            col_name, column_type, value, value_type = match.groups()
            column_type = column_type.strip().lower()
            value_type = value_type.strip().lower()
            col_name = col_name.strip()
            print(f"[DEBUG] Parsed extended format → col='{col_name}', col_type='{column_type}', value='{value}', val_type='{value_type}'")
            if column_type in allowed_column_types or value_type in allowed_value_types:
                columns.append(col_name)
            else:
                print(f"[TYPE_ERROR] Skipping column '{col_name}' due to unexpected types: col_type='{column_type}', val_type='{value_type}'")
            continue
        match = re.match(r"(.+?) \((.+?)\) is (.+)", part)
        if match:
            col_name, dtype, _ = match.groups()
            dtype = dtype.strip().lower()
            col_name = col_name.strip()
            print(f"[DEBUG] Parsed fallback format → col='{col_name}', dtype='{dtype}'")
            if dtype in allowed_column_types or dtype in allowed_value_types:
                columns.append(col_name)
            else:
                print(f"[TYPE_ERROR] Skipping column '{col_name}' due to unexpected dtype: '{dtype}'")
        else:
            print(f"[PARSE_ERROR] Could not parse segment: '{part}'")
    return columns


def is_strict_ip(value: str) -> bool:
    value = str(value).strip()
    if value.replace('.', '').isdigit():
        return False
    if '.' in value and value.count('.') != 3:
        return False
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False



def convert_text_to_tabular_data(text_list: list[str], columns: list[str], num_cols: list[str], ip_cols: list[str]) -> pd.DataFrame:
    data = []  
    for text in text_list:
        is_valid, extracted_data = validate_sample_completeness_and_types(text, columns, num_cols, ip_cols)
        if not is_valid:
            print(f"[SKIP] Skipping invalid sample: {text[:100]}...")
            continue
        row_dict = {}
        parse_failed = False
        for col_name in columns:
            col_data = extracted_data[col_name]
            is_numeric = col_name in num_cols
            parsed_value = parse_and_validate_value(
                col_data['value'], 
                col_data['dtype'], 
                col_name, 
                is_numeric
            )
            if parsed_value is None and col_data['value'] != "missing":
                print(f"[PARSE_FAIL] Failed to parse {col_name} = {col_data['value']}")
                parse_failed = True
                break
            
            row_dict[col_name] = parsed_value
        if not parse_failed:
            data.append(row_dict)
        else:
            print(f"[SKIP] Skipping sample due to parse failure: {text[:100]}...")
    return pd.DataFrame(data)

def calculate_distribution(data: pd.DataFrame, feature: str) -> tp.Union[list, dict]:
    if data[feature].dtype == "float":
        distribution = data[feature].to_list()
    else:
        distribution = data[feature].value_counts(1).to_dict()
    return distribution

def create_categorical_values_dict(data, cat_cols):
    categorical_values = {}
    for col in cat_cols:
        if col in data.columns:
            unique_values = data[col].dropna().unique()
            # Convert to set for faster lookup and remove any remaining null values
            categorical_values[col] = set(str(val) for val in unique_values if pd.notna(val))
            #print(f"Column '{col}': {len(categorical_values[col])} unique values")
    
    return categorical_values

def detect_ip_columns(df, sample_size=4, max_missing_ratio=0.5):
    ip_columns = []
    try:
        for col in df.columns:
            if not pd.api.types.is_string_dtype(df[col]):
                continue
            missing_ratio = df[col].isna().mean()
            if missing_ratio > max_missing_ratio:
                print(f"[INFO] Skipping column '{col}' (missing ratio: {missing_ratio:.1%})")
                continue
            non_na = df[col].dropna()
            if len(non_na) == 0:
                continue
            print(f"[INFO] Analyzing column: {col} with {len(non_na)} non-NA values")
            sample = non_na.sample(min(sample_size, len(non_na)))
            ip_count = sample.apply(is_ip_address).sum()
            if ip_count > 0.8 * len(sample):
                ip_columns.append(col)
                print(f"[INFO] Detected IP column: {col} ({ip_count}/{len(sample)} IPs)")
                
    except Exception as e:
        print(f"[ERROR] Failed to detect IP columns: {e}")
        raise e
    
    return ip_columns

def restore_full_structure(generated_df, original_df, dropped_columns):
    for col, default_value in dropped_columns.items():
        generated_df[col] = default_value
    return generated_df[original_df.columns.tolist()]

def check_token_overflow(sample_text, col, dtype, tokenizer, vocab_size, max_value_length=50, max_sequence_length=1024):
    hypothetical_value = "x" * max_value_length  
    test_prompt = f"{sample_text}{col} ({dtype}) is {hypothetical_value}; "
    
    try:
        test_inputs = tokenizer(test_prompt, return_tensors="pt", truncation=True, max_length=max_sequence_length)
        test_max_token_id = test_inputs["input_ids"].max().item()
        test_sequence_length = test_inputs["input_ids"].shape[1]

        vocab_overflow = test_max_token_id >= vocab_size
        sequence_overflow = test_sequence_length >= (max_sequence_length - 100) 
        
        if vocab_overflow:
            print(f"[DEBUG] Vocab overflow detected: max_token_id={test_max_token_id}, vocab_size={vocab_size}")
        if sequence_overflow:
            print(f"[DEBUG] Sequence overflow detected: sequence_length={test_sequence_length}, max_allowed={max_sequence_length-100}")
        
        return vocab_overflow or sequence_overflow
    except Exception as e:
        print(f"[ERROR] Error in overflow check: {e}")
        return True 





# Add this code after your model_state initialization (around line 300):

# Create categorical values dictionary

def create_column_type_mapping(columns_info: dict) -> dict:
    """Create a mapping of column names to their expected types for validation"""
    type_mapping = {}
    
    for col in columns_info['num_cols']:
        type_mapping[col] = 'numeric'
    
    for col in columns_info['cat_cols']:
        type_mapping[col] = 'categorical'
    
    for col in columns_info['special_cols']:
        type_mapping[col] = 'special'
        
    for col in columns_info['mixed_cols']:
        type_mapping[col] = 'mixed'
    
    return type_mapping

def estimate_token_budget(model_state, tokenizer, sample_size=100):
    sample_df = model_state["train_data"].sample(n=min(sample_size, len(model_state["train_data"])))
    tokens_per_row = []

    for _, row in sample_df.iterrows():
        formatted = format_tabular_row(row.to_dict(), model_state)
        tokenized = tokenizer.encode(formatted, truncation=False)
        tokens_per_row.append(len(tokenized))

    avg_tokens = int(np.mean(tokens_per_row))
    max_tokens = int(np.max(tokens_per_row))
    
    print(f"[INFO] Estimated avg token length per row: {avg_tokens}")
    print(f"[INFO] Estimated max token length per row: {max_tokens}")
    
    return avg_tokens, max_tokens



def process_generated_value(raw_value, col, ip_cols, num_cols, time_cols, cat_cols, 
                        cat_col_dict, categorical_values=None, check_is_valid_ip=None, 
                        is_timestamp_value=None):
    """
    Process and clean a generated value based on column type and constraints.
    
    FIXED VERSION - Corrected logic flow issues
    """
    
    print(f"\n[DEBUG] 🔄 Processing column '{col}' with raw value: '{raw_value}'")
    print(f"[DEBUG] Column classifications - IP: {col in ip_cols}, Numeric: {col in num_cols}, Time: {col in time_cols}, Cat: {col in cat_cols}")

    # Step 1: Initial delimiter-based cleaning
    if ";" in raw_value:
        value = raw_value.split(";")[0].strip()
        print(f"[DEBUG] Using value before semicolon: '{value}'")
    else:
        for delimiter in [",", ".", "\n", " "]:
            if delimiter in raw_value:
                value = raw_value.split(delimiter)[0].strip()
                print(f"[DEBUG] Using value before delimiter '{delimiter}': '{value}'")
                break
        else:
            value = raw_value[:30].strip()
            print(f"[WARN] No delimiter found in generated value for {col}. Using first 30 chars: '{value}'")

    # Step 2: Strip trailing non-alphanumeric characters
    original_value = value
    while value and not (value[-1].isalnum() or value[-1] in ['.', '_']):
        value = value[:-1].strip()
    
    if value != original_value:
        print(f"[DEBUG] Stripped trailing chars: '{original_value}' -> '{value}'")

    # Now process based on column type - FIXED LOGIC STRUCTURE
    
    # Step 3: Process IP columns FIRST (most specific)
    if col in ip_cols:
        print(f"[DEBUG] 🌐 Processing as IP column: {col}")
        
        # Look for IP tags first
        ip_match = re.search(r"<ip>(.*?)</ip", value)
        print(f"[DEBUG] IP tag match: {ip_match}")
        
        if ip_match:
            extracted_ip = ip_match.group(1).strip()
            print(f"[DEBUG] Extracted IP from tags: '{extracted_ip}'")
            if check_is_valid_ip and check_is_valid_ip(extracted_ip):
                value = extracted_ip
                print(f"[DEBUG] ✅ Valid IP from tags: '{value}'")
            else:
                print(f"[DEBUG] ❌ Invalid IP from tags: '{extracted_ip}'")
                value = ""
        else:
            # Check if value is directly a valid IP
            if check_is_valid_ip and check_is_valid_ip(value):
                print(f"[DEBUG] ✅ Value is directly a valid IP: '{value}'")
                value = value.strip()
            else:
                print(f"[DEBUG] ❌ Invalid IP value: '{value}'")
                value = ""
    
    # Step 4: Process numeric columns (INDEPENDENT of IP processing)
    elif col in num_cols:
        print(f"[DEBUG] Processing as numeric column: {col}")
        
        numeric_match = re.search(r'-?\d+\.?\d*', value)
        print(f"[DEBUG] Numeric regex match: {numeric_match}")
        
        if numeric_match:
            numeric_str = numeric_match.group(0)
            print(f"[DEBUG] Extracted numeric string: '{numeric_str}'")
            
            try:
                float_val = float(numeric_str)
                if float_val.is_integer():
                    value = int(float_val)
                    print(f"[DEBUG] Converted to int: {value}")
                else:
                    value = float_val
                    print(f"[DEBUG] Kept as float: {value}")
            except ValueError as e:
                print(f"[DEBUG] Failed to convert '{numeric_str}' to number: {e}")
                value = ""
        else:
            print(f"[DEBUG] No numeric pattern found in: '{value}'")
            value = ""
    
    # Step 5: Process timestamp columns (INDEPENDENT)
    elif col in time_cols:
        print(f"[DEBUG] Processing as timestamp column: {col}")
        
        if is_timestamp_value and is_timestamp_value(value):
            value = value.strip()
            print(f"[DEBUG] Valid timestamp: '{value}'")
        else:
            print(f"[DEBUG] Invalid timestamp: '{value}'")
            value = ""
    
    # Step 6: Process categorical columns (INDEPENDENT)
    elif col in cat_cols:
        print(f"[DEBUG] Processing as categorical column: {col}")
        
        # Get valid categories for this column
        valid_categories = cat_col_dict.get(col, [])
        print(f"[DEBUG] Valid categories for '{col}': {valid_categories}")
        
        if not valid_categories:
            print(f"[DEBUG]  No valid categories found for '{col}', keeping value as-is")
            # Keep the value as-is if no valid categories defined
        else:
            # Check if current value is in valid categories (case-insensitive)
            value_lower = value.lower()
            valid_categories_lower = [str(cat).lower() for cat in valid_categories]
            
            if value_lower in valid_categories_lower:
                # Find the properly cased version
                for cat in valid_categories:
                    if str(cat).lower() == value_lower:
                        value = cat
                        print(f"[DEBUG]  Exact match found: '{value}'")
                        break
            else:
                # Try substring matching
                matched = False
                for cat in valid_categories:
                    if value_lower in str(cat).lower():
                        value = cat
                        print(f"[DEBUG] ✅ Substring match found: '{value}'")
                        matched = True
                        break
                
                if not matched:
                    print(f"[DEBUG] ❌ Value '{value}' not found in valid categories")
                    print(f"[DEBUG] Using first valid category: '{valid_categories[0]}'")
                    value = valid_categories[0]
        
        # Additional check with categorical_values if provided
        if categorical_values and col in categorical_values:
            additional_cats = categorical_values[col]
            #print(f"[DEBUG] Additional categorical values: {additional_cats}")
            
            # Similar matching logic for additional categories
            matched = False
            for cat in additional_cats:
                if str(cat).lower() == value.lower():
                    value = cat
                    print(f"[DEBUG] ✅ Additional exact match: '{value}'")
                    matched = True
                    break
            
            if not matched:
                for cat in additional_cats:
                    if str(cat).lower() in value.lower():
                        value = cat
                        print(f"[DEBUG] ✅ Additional substring match: '{value}'")
                        break
    
    # Step 7: Handle unknown column types
    else:
        print(f"[DEBUG] ❓ Unknown column type for '{col}', keeping value as-is: '{value}'")
    
    print(f"[DEBUG] 🏁 Final processed value for '{col}': '{value}' (type: {type(value)})")
    return value


def apply_final_sparsity_filter(sample, sparsity_info, sparsity_samplers):
    """Apply final filter to ensure sparsity patterns are respected"""
    filtered_sample = sample.copy()
    
    for col, value in sample.items():
        if col in sparsity_samplers:
            sampler = sparsity_samplers[col]
            
            # For very sparse columns, apply additional null filtering
            if sampler['strategy'] == 'very_sparse' and value is not None:
                if np.random.random() < 0.3:  # 30% chance to null out even generated values
                    filtered_sample[col] = None
    
    return filtered_sample


def create_sparsity_sampler(df, sparsity_info):

    samplers = {}
    
    for col, info in sparsity_info.items():
        null_ratio = info['null_ratio']
        
        if info['is_very_sparse']:
            samplers[col] = {
                'null_probability': min(0.98, null_ratio + 0.05),
                'strategy': 'very_sparse'
            }
        elif info['is_sparse']:
            # For sparse columns, maintain similar null ratio
            samplers[col] = {
                'null_probability': null_ratio,
                'strategy': 'sparse'
            }
        else:
            samplers[col] = {
                'null_probability': max(0.01, null_ratio - 0.05),  
                'strategy': 'dense'
            }
            
        print(f"Sampler for '{col}': null_prob={samplers[col]['null_probability']:.3f}, "
              f"strategy={samplers[col]['strategy']}")
    
    return samplers

def get_few_shot_examples(model_state, feature_order, k=2):
    train_data = model_state["train_data"]
    valid_rows = train_data.dropna(thresh=len(train_data.columns) * 0.5) 
    if len(valid_rows) < k:
        valid_rows = train_data.dropna() 
    if len(valid_rows) < k:
        valid_rows = train_data 
    samples = valid_rows.sample(n=min(k, len(valid_rows)), random_state=42)
    examples = []
    for _, row in samples.iterrows():
        row_text = ""
        for col in feature_order:
            if col in model_state.get("ip_cols", []):
                dtype = "ip_col/ip"
            elif col in model_state.get("num_cols", []):
                val = row[col]
                if pd.isna(val):
                    dtype = "numeric_col/float"
                elif isinstance(val, int) or (isinstance(val, float) and val.is_integer()):
                    dtype = "numeric_col/int"
                else:
                    dtype = "numeric_col/float"
            elif col in model_state.get("time_cols", []):
                dtype = "timestamp_col/cat"
            elif col in model_state.get("cat_cols", []):
                dtype = "cat_col/cat"
            else:
                dtype = "cat_col/unknown"
            value = format_value(row[col])
            row_text += f"{col} ({dtype}) is {value}; "
        
        examples.append(f"<start> {row_text.strip()} <end>")
    
    return examples