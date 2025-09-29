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
from hashlib import md5
from generation_utilities import *
from validation_utilities import current_column_status_check
from debug_utilities import *
from format_utilities import check_is_valid_ip, format_value, get_dtype, get_dtype_feature, is_timestamp_value, analyze_columns, clean_dataset
from training_utilities import generate_column_type_map
import random
import ipaddress
from Training import create_functional_dependency_graph, hyfd_file_to_fd_csv


# This function is used to append all the columns filled with either empty values of only one type of value
def restore_full_structure(generated_df, original_df, dropped_columns):
    for col, default_value in dropped_columns.items():
        generated_df[col] = default_value
    return generated_df[original_df.columns.tolist()]
#Adds a row from the acutal dataset to the prompt
def get_few_shot_prompt(model_state, feature_order, k=1):
    print(f"[DEBUG] Generating few-shot prompt with k={k} samples")
    samples = model_state["train_data"].sample(n=k) 
    numeric_cols = model_state.get("numeric_cols", [])
    cat_cols = model_state.get("cat_cols", [])
    ip_cols = model_state.get("ip_cols", [])
    time_cols = model_state.get("time_cols", [])
    rows = []
    for _, row in samples.iterrows():
        row_text = ""
        for col in feature_order:
            value = format_value(row[col])
            row_text += f"{col} is {value}; "  
        rows.append(f"<start> {row_text.strip()} <end>")
    return "\n".join(rows)




counter = 0
COLUMN_REGEX = r"(.+?) is (.+)"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#add the path to the model
tokenizer = AutoTokenizer.from_pretrained("/home/user/cpadilla/My_MODEL/Thesis_code/TEST_trainer-29")
special_tokens = {
      'additional_special_tokens': ['<start>', '<end>', '<missing>', '<ip>', '</ip>']
}
num_added_tokens = tokenizer.add_special_tokens(special_tokens)
tokenizer.pad_token = '<pad>'

#add the path to the model
base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    torch_dtype=torch.float16, 
    device_map="auto"  
).to(device)
base_model.resize_token_embeddings(len(tokenizer))

#add the path to the model
model = PeftModel.from_pretrained(
    base_model,
    "",
    torch_dtype=torch.float16
)

model = model.merge_and_unload().to(device)

print("[INFO] Setting up tokenizer and resizing model embeddings...")


print(f"[INFO] Added {num_added_tokens} special tokens")
#add path to the actual file
file_path = r"/content/drive/MyDrive/My_MODEL/SYNScan1REAL.csv"
train_data, dropped_columns, original_col_order = clean_dataset(file_path, delimiter=";", verbose=True)
#rename if necessary, train_data is the dataset with columns that have more one type of value
train_data.to_csv("cleaned_train_data1.csv", index=False)
file_path1 = "cleaned_train_data1.csv"
# here comes the result path to the output of the application of the hyfd algorithm
result_path = ""
def validate_input_ids(tokenized, tokenizer, model):
    vocab_size = model.get_input_embeddings().weight.shape[0]
    max_token_id = tokenized["input_ids"].max().item()
    if max_token_id >= vocab_size:
        raise ValueError(f"Token ID {max_token_id} exceeds model vocab size {vocab_size}")

def attentive_generation(
    model_state: dict,
    number_of_samples=10,
    first_col=None,
    max_new_tokens=30,
    device: str ="cuda",
    drop_nan=False,
    temperature=0.9,
    random_feature_order: bool = True,
    k=50,
    fd_column_order: list = None,
    few_shot_prompt: int=2,
) -> pd.DataFrame:
    import gc
    import random
    import tqdm
    import pandas as pd
    import torch

    model = model_state["model"]
    tokenizer = model_state["tokenizer"]
    data = model_state["train_data"]
    columns = model_state.get("columns", [])
    ip_cols = model_state.get("ip_cols", [])
    time_cols = model_state.get("time_cols", [])
    cat_cols = model_state.get("cat_cols", [])
    float_cols = model_state.get("float_cols", [])
    int_cols = model_state.get("int_cols", [])
    mixed_numeric_cols = model_state.get("mixed_numeric_cols", [])
    numeric_cols = int_cols + float_cols + mixed_numeric_cols
    always_missing_cols = model_state.get("always_missing_cols", [])
    device = torch.device(device)
    categorical_values = {col: model_state.get("categorical_values", {}).get(col, []) for col in columns if col.startswith("cat_col/") or col.startswith("ip_col/") or col.startswith("time_col/")}
    model.to(device).eval()
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    conditional_col = model_state.get("conditional_col")
    conditional_col_dist = model_state.get("conditional_col_distri")
    cat_col_dict = create_categorical_values_dict(model_state["train_data"], cat_cols)
    synthetic_data = []
    seen_signatures = set()
    for col in cat_cols:
        if col == conditional_col and isinstance(conditional_col_dist, dict):
            categorical_values[col] = list(conditional_col_dist.keys())   
    model_state["model"] = model
    model.to(device)
    device = torch.device(device)
    model.eval()
    categorical_values = create_categorical_values_dict(model_state["train_data"], cat_cols)
    print(f"[DEBUG] Categorical values dictionary KEYS: {categorical_values.keys()}")
    print(f"[DEBUG] Categorical values dictionary VALUES: {numeric_cols}")
    with tqdm.tqdm(total=number_of_samples) as pbar:
        print(f"[INFO] Starting generation of {number_of_samples} samples...")
        for i in range(number_of_samples):
            try:
                print(f"\n[INFO] Generating sample {i+1}\n")
                if fd_column_order is None:
                    print("[INFO] No functional dependency order provided, using original column order.")
                    print(f"THIS IS TEH FILE PATH: {file_path}\n")
                    data_path = file_path
                    #add the name of the hyfd path output
                    result_path = "/content/drive/MyDrive/My_MODEL/cleaned_data2.json"
                    df, _, _ = clean_dataset(data_path, delimiter=";", verbose=False)
                    df.to_csv("cleaned_data2.csv", index=False)
                    data_path = "cleaned_data2.csv"
                    print(f"\nTHIS IS THE LENGTH OF THE DATAFRAME: {len(df.columns)}\n")

                    if data_path and result_path:
                        print(f"[INFO] Generating functional dependency order from {data_path} with top_k={k}")
                        clean_ordered_columns = create_functional_dependency_graph(df, "cleaned_confidences_SYNScan1.csv")
                        fd_column_order = clean_ordered_columns
                        print(f"\nTHIS IS THE LENGTH OF THE FD COLUMN ORDER: {len(fd_column_order)}\n")
                        print(f"\nTHIS IS THE FD COLUMN ORDER: {fd_column_order}\n")
                    else:
                        fd_column_order = columns.copy()
                feature_names = fd_column_order
                print(f"\nTHIS IS THE LENGTH OF THE FD COLUMN ORDER: {len(fd_column_order)}\n")
                examples = get_few_shot_prompt(model_state, feature_names, k=few_shot_prompt)
                print(f"[DEBUG] Few-shot prompt: {examples}\n")

                print(f"[DEBUG] Feature names after randomization: {set(feature_names)}\n")
                print(f"[DEBUG] Feature names after randomization: {len(set(feature_names))}\n")
                print(f"[DEBUG] column names: {set(columns)}\n")
                print(f"[DEBUG] Column names length: {len(set(columns))}\n")
                assert set(feature_names) == set(columns), "[ERROR] Feature names don't match original column set!"
                sample_text = f"{examples}\n<start> "
                sample_values = {}
                for col in feature_names:
                      check_prompt = f"{col} is"
                      prompt = f"{sample_text}{check_prompt}"
                      print(f"\n[DEBUG] Prompt for column {col}: {prompt}\n")
                      inputs = tokenizer(prompt, return_tensors="pt").to(device)
                      try:
                          semicolon_token = tokenizer.encode(",")[0] if "," in tokenizer.decode(list(range(1000))) else None
                          vocab_size = model.get_input_embeddings().weight.shape[0]
                          input_ids = inputs["input_ids"]
                          vocab_limit = 123260
                          print("THIS IS THE SIZE OF THE INPUT IDS: ", inputs["input_ids"].max().item())
                          output = model.generate(
                              inputs["input_ids"],
                              max_length=len(inputs["input_ids"][0]) + 30,
                              temperature=temperature,
                              pad_token_id=tokenizer.eos_token_id,
                              eos_token_id=semicolon_token,
                              do_sample=True
                          )
                          counter += 1
                          print(f"[DEBUG] Generated output with semicolon\n")
                          
                      except:
                          print(f"[ERROR] Failed to generate sample {i+1} for column {col}. Retrying without semicolon token.")
                          output = model.generate(
                              inputs["input_ids"],
                              max_length=len(inputs["input_ids"][0]) + 30,
                              temperature=temperature,
                              pad_token_id=tokenizer.eos_token_id,
                              do_sample=True
                          )
                      generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
                      print(f"THIS IS THE GENERATED TEXT: {generated_text}")
                      generated_text = generated_text.replace("<|begin_of_text|>", "").strip()
                      print(f"\n[DEBUG] Generated text for column {col}: {generated_text}\n")
                      elements = generated_text.split('<start>')
                      raw_value = elements[-1]
                      generated_text = raw_value
                      print(f"[DEBUG] Raw value extracted: {raw_value}\n")
                      start_idx = raw_value.find(check_prompt)
                      print(f"[DEBUG] Start index of prompt '{check_prompt}': {start_idx}\n")
                      if start_idx == -1:
                          print(f"[ERROR] Prompt not found in generated_text for {col}")
                          raw_value = generated_text.strip()  
                          print(f"[DEBUG] Using entire generated text as raw value: '{raw_value}'")
                      else:
                          print(f"[DEBUG] Found prompt at index {start_idx} in generated_text")
                          start_pos = start_idx + len(check_prompt.strip())
                          end_pos = generated_text.find(';', start_pos)
                          
                          if end_pos != -1:
                              value = generated_text[start_pos:end_pos].strip()
                              print(f"[DEBUG] Extracted value herererer: '{value}'")
                          else:
                              value = generated_text[start_pos:].strip()
                              print(f"[DEBUG] Extracted value (no semicolon) rererere: '{value}'")

                          print(f"[DEBUG] Extracted raw value we are for {col}: '{value}'")

                      if col in ip_cols:
                          print(f"[DEBUG] Processing IP column: {col}")
                          ip_match = re.search(r"<ip>(.*?)</ip>", value)
                          print(f"[DEBUG] IP match: {ip_match}")
                          print(f"[DEBUG] Value before IP check: {value}")

                          if ip_match:
                              extracted_ip = ip_match.group(1).strip()
                              print(f"[DEBUG] Extracted IP from tags: {extracted_ip}")
                              if check_is_valid_ip(extracted_ip):
                                  value = extracted_ip
                                  print(f"[DEBUG] Valid IP extracted: {value}")
                              else:
                                  print(f"[DEBUG] Invalid IP after tag extraction: {extracted_ip}")
                                  value = ""
                          else:
                              if check_is_valid_ip(value):
                                  print(f"[DEBUG] Valid raw IP without tags: {value}")
                              else:
                                  print(f"[WARN] Invalid IP generated for {col}: {value}")
                                  value = ""
                      else:
                          if ";" in value:
                              print(f"\nTHIS IS THE CURRENT VALUE: {value} \n")
                              value = value.split(";")[0].strip()
                              print(f"[DEBUG] Using value before semicolon: {value}")
                          else:
                              for delimiter in ["\n", ",", " ", "."]:
                                  if delimiter in value:
                                      value = value.split(delimiter)[0].strip()
                                      print(f"[DEBUG] Using value before delimiter '{delimiter}': {value}")
                                      break
                              else:
                                  value = str(value[:30]).strip()
                                  print(f"[DEBUG] No delimiter found, using first 30 chars: {value}")
                                  value = str(value)
                                  print(f"[WARN] No delimiter found in generated value for {col}. Using first 30 chars: {value}")


                          if col in int_cols or col in float_cols or col in mixed_numeric_cols:
                              if not isinstance(value, str):
                                  print(f"[DEBUG] Converting non-string value to string: {type(value)} = {value}")
                                  value = str(value)
                              
                              numeric_match = re.search(r'-?\d+\.?\d*', value)
                              print(f"[DEBUG] Raw value before the other : {repr(value)}")
                              value = str(value).strip()
                              print(f"[DEBUG] Stripped value after the other: {repr(value)}")
                              print(f"[DEBUG] this is the Numeric match: {numeric_match}")
                              
                              if numeric_match:
                                  print(f"[DEBUG] Raw value here now: {repr(value)}")
                                  print(f"[DEBUG] Stripped value here now: {repr(value)}")
                                  value = numeric_match.group(0)
                                  print(f"[DEBUG] Extracted numeric value: {value}")
                                  try:
                                      float_val = float(value)
                                      if float_val.is_integer():
                                          value = str(int(float_val))
                                          print(f"[DEBUG] Converted numeric value to int: {value}")
                                      else:
                                          value = str(float_val)
                                          print(f"[DEBUG] Kept numeric value as float: {value}")
                                  except ValueError:
                                      print(f"[WARN] Could not convert value '{value}' to float.")
                              else:
                                  print(f"[DEBUG] No numeric match found in value: {value}")
                                  print(f"[DEBUG] HEREERERE Value for {col} is not numeric: {value}")
                                  value = ""

                      if col in time_cols:
                          print(f"[DEBUG] Processing timestamp column: {col} and this is the value: {value}")
                          if is_timestamp_value(value):
                              print(f"[DEBUG] Detected timestamp value for {col}: {value}")
                              if isinstance(value, str):
                                  value = value.strip()
                                  print(f"[DEBUG] Stripped timestamp value: {value}")
                              else:
                                  value = value

                          else:
                              print(f"[DEBUG] Invalid timestamp value for {col}: {value}")
                              value = ""
                      if col in always_missing_cols:
                          value = "missing"

                      elif col in cat_cols:
                          raw_value = value
                          print(f"[DEBUG] Normalizing value for column {col}: {value} (type: {type(value)})")
                          try:
                              norm_value = str(value).strip().lower()
                          except Exception as e:
                              print(f"[ERROR] Failed to normalize value: {value} — Type: {type(value)} — Error: {e}")
                              norm_value = ""
                          
                          valid_cats = train_data[col].unique().tolist()
                          contains_nan = any(isinstance(val, float) and np.isnan(val) for val in valid_cats)
                          if contains_nan and "missing" not in valid_cats:
                            valid_cats.append("missing")

                          if isinstance(valid_cats, set):
                              valid_cats = list(valid_cats)
                          matched = False
                          print(f"[DEBUG] Categorical matching for {col}:")

                          
                          if any(char in norm_value for char in ['<', '>', '-', '?', '!', '@', '#']):
                              print(f"WE HAVE GOTTEN SO FAR HERE, {norm_value}")
                              print(f"[DEBUG] Special characters detected, using exact matching only")
                              for cat in valid_cats:
                                  cat = str(cat)
                                  if norm_value == cat.strip().lower():
                                      value = cat
                                      matched = True
                                      print(f"[DEBUG] Exact match found: '{cat}'")
                                      break
                          else:

                              for cat in valid_cats:
                                  cat = str(cat)
                                  if norm_value == str(cat).strip().lower():
                                      value = cat
                                      matched = True
                                      print(f"[DEBUG] Exact match found: '{cat}'")
                                      break
                              
                              if not matched:
                                  for cat in valid_cats:
                                      cat = str(cat)
                                      cat_lower = cat.strip().lower()
                                      if (len(norm_value) >= 3 and  
                                          norm_value in cat_lower and 
                                          len(norm_value) / len(cat_lower) > 0.5): 
                                          value = cat
                                          matched = True
                                          print(f"[DEBUG] Substring match found: '{cat}'")
                                          break
                          
                          if not matched:
                            print(f"[DEBUG] No match found for '{norm_value}'. Using first valid category.")
                            if valid_cats:
                                value = str(random.choice(valid_cats))
                                print(f"[DEBUG] Using fallback category: '{value}'")
                            else:
                                value = raw_value.strip()
                                print(f"[DEBUG] No valid categories, keeping original: '{value}'")

                          
                          if col in ip_cols and "<ip>" in value:
                              ip_match = re.search(r"<ip>(.*?)</ip>", value)
                              if ip_match:
                                  value = ip_match.group(1).strip()
                                  print(f"[DEBUG] Extracted IP: {value}")


    
                      print(f"[DEBUG] Final value for {col}: {value}")
                      sample_values[col] = value
                      print(f"[DEBUG] Sample values so far: {sample_values}")

                      sample_text += f"{col} is {value}; "
                      print(f"[DEBUG] Updated sample text: {sample_text}")
                
                ordered_sample = {feature: sample_values.get(feature, "") for feature in columns}
                print(f"[DEBUG] Ordered sample: {ordered_sample}")
                synthetic_data.append(ordered_sample)
                print(f"[INFO] Synthetic data so far: {len(synthetic_data)} samples")

                pbar.update(1)
            except Exception as e:
                print(f"[ERROR] LAST ERROR: {col} Failed to generate sample {i+1}: {e}")
                break
                

    if synthetic_data:
        df = pd.DataFrame(synthetic_data)
        print(f"[INFO] Generated {len(df)} samples successfully.")
        #add the name of the original file to add back the missing columns bewre of teh correct delimite
        REAL_FILE = r""
        OG_data = pd.read_csv(REAL_FILE, delimiter=";")
        df = restore_full_structure(df, OG_data, dropped_columns)

        df.replace("missing", np.nan, inplace=True)


        for col in numeric_cols:
            try:
                coerced = pd.to_numeric(df[col], errors='coerce')
                if pd.api.types.is_integer_dtype(df[col]) or (coerced.dropna() == coerced.dropna().astype(int)).all():
                    df[col] = coerced.astype('Int64') 
                else:
                    df[col] = coerced.astype('float64')
            except Exception as e:
                print(f"[WARN] Could not coerce column '{col}': {e}")
        return df.head(number_of_samples)
    else:
        print("[WARN] No valid samples generated.")
        return pd.DataFrame(columns=columns)




def generate_with_incremental_save(
    model_state: dict,
    output_file: str,
    n_samples: int,
    starting_prompts: tp.Optional[tp.Union[str, list[str]]] = None,
    temperature: float = 0.6,
    k: int = 100,
    max_length: int = 30,
    max_new_tokens: int = 10,
    drop_nan: bool = False,
    device: str = "cuda",
    new_approach: bool = True,
    random_feature_order: bool = True,
    save_every: int = 50,
    few_shot_prompt: int=2,
)-> pd.DataFrame:

    feature_type_map = generate_column_type_map(model_state)
    print(f"\n[DEBUG] Feature type map: {feature_type_map}\n")
    
    if not validate_model_state(model_state):
        raise ValueError("Invalid model_state provided")
    if device is None:
        device = globals()['device']
    
    print(f"[INFO] Starting incremental generation of {n_samples} samples...")
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Will save to file every {save_every} valid samples")
    print(f"[INFO] Output file: {output_file}")

    model = model_state["model"]
    if torch.cuda.is_available() and not hasattr(model, 'hf_device_map'):
        model = model.to(device)
    
    model.eval()

    tokenizer = model_state["tokenizer"]
    columns = [col.strip() for col in model_state.get("columns", [])]
    numeric_cols = [col.strip() for col in model_state.get("numeric_cols", [])]
    ip_cols = [col.strip() for col in model_state.get("ip_cols", [])]
    data = model_state["train_data"]
    values = data[columns]
    conditional_col = model_state.get("conditional_col")
    if conditional_col is None:
        conditional_col = columns[0] if columns else None
        value_counts = train_data[conditional_col].value_counts(normalize=True)
        conditional_col_distri = value_counts.to_dict()
    
    model_state["conditional_col"] = conditional_col

    values_as_dicts = data[columns].to_dict(orient="records")


    categorical_columns = [col for col in columns if col not in numeric_cols]
    print(f"\nTHESE ARE THE CATEGORICAL COLUMNS: {categorical_columns}")

    if isinstance(starting_prompts, str):
        print(f"\nTHIS IS THE STARTING PROMPTS: {starting_prompts}\n")
        starting_prompts = [starting_prompts]
    if starting_prompts is not None:
        formatted_prompts = [
            prompt if prompt.startswith("<start>") else f"<start> {prompt} <end>"
            for prompt in starting_prompts
        ]
    else:
        formatted_prompts = ["<start>"]


    header_written = False
    accumulated_samples = []
    total_saved = 0
    already_generated = 0
    retry_count = 0

    if new_approach:
        return attentive_generation(
            model_state = model_state,
            number_of_samples = n_samples,
            first_col = starting_prompts,
            max_new_tokens = max_new_tokens,
            device = device,
            few_shot_prompt = few_shot_prompt,
            )

    with tqdm.tqdm(total=n_samples, desc="[GEN] Generating samples", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]") as pbar:
        batch_num = 0
        with torch.no_grad(): 
            while already_generated < n_samples:
                batch_num += 1
                prompts_batch = formatted_prompts * ((k // len(formatted_prompts)) + 1)
                prompts_batch = prompts_batch[:k]

                pbar.set_postfix({
                    'Batch': batch_num,
                    'Valid': already_generated,
                    'Saved': total_saved,
                    'Retries': retry_count,
                    'GPU_GB': f"{torch.cuda.memory_allocated() / 1024**3:.1f}" if torch.cuda.is_available() else "N/A"
                })


                inputs = tokenizer(prompts_batch, return_tensors="pt", padding=True, truncation=True).to(model.device)
                vocab_size = model.get_input_embeddings().weight.shape[0]
                if inputs["input_ids"].max() >= vocab_size:
                    print("Token ID exceeds vocab size!")
                    print("Max token ID:", inputs["input_ids"].max().item())
                    print("Model vocab size:", vocab_size)
                    raise RuntimeError("Bad tokenizer or prompt tokens")
                if torch.cuda.is_available():
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                
                try:
                    if k > 10:
                        print(f"[INFO] Generating batch {batch_num} ({k} samples)...")
                    with torch.cuda.amp.autocast() if torch.cuda.is_available() else torch.nullcontext():
                        tokens = model.generate(
                            inputs["input_ids"],
                            attention_mask=inputs["attention_mask"],
                            max_length=max_length,
                            temperature=temperature,
                            do_sample=True,
                            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                            use_cache=True, 
                            num_beams=1)
                    if torch.cuda.is_available():
                        tokens = tokens.cpu()
                    print("\nTHESE ARE THE TOKENS WE GENERATED: ", tokens )
                    
                    decoded = tokenizer.batch_decode(tokens, skip_special_tokens=True)
                    print(f"\n[DEBUG] Decoded batch {batch_num}: {decoded[:3]}...")
                    if batch_num <= 3:
                        print(f"\n[DEBUG] Sample from batch {batch_num}: {decoded[0][:100]}...")
                    
                    df = convert_text_to_tabular_data(decoded, columns=columns, int_cols=int_cols, float_cols=float_cols, ip_cols=ip_cols, time_cols=time_cols, cat_cols=cat_cols, always_missing_cols=always_missing_cols, train_data=train_data )
                    print(f"\n[DEBUG] Converted DataFrame shape: {df.shape}")

                    df = df.dropna(how="all")
                    if drop_nan:
                        df = df.dropna()
                    print(f"\n[DEBUG] DataFrame after dropping NaNs: {df.shape}")

                    for col in numeric_cols:
                        if col in df.columns:
                            print(f"\n[DEBUG] Processing numeric column: {col}")
                            coerced = pd.to_numeric(df[col], errors="coerce")
                            print(f"\n[DEBUG] Coerced numeric column '{col}' with {coerced.isna().sum()} NaNs")
                            df[col] = coerced
                            df = df[coerced.notnull() | df[col].isna()]

                    if not df.empty:
                        accumulated_samples.append(df)
                        count = len(df)
                        already_generated += count
                        pbar.update(count)

                        current_accumulated = sum(len(df_acc) for df_acc in accumulated_samples)

                        if current_accumulated >= save_every or already_generated >= n_samples:
                            if accumulated_samples:
                                combined_df = pd.concat(accumulated_samples, ignore_index=True)
                                remaining_needed = n_samples - total_saved
                                if len(combined_df) > remaining_needed:
                                    combined_df = combined_df.head(remaining_needed)
                                combined_df = combined_df[columns]
                                if not header_written:
                                    combined_df.to_csv(output_file, index=False, mode='w')
                                    header_written = True
                                    print(f"[SAVE] Created file with {len(combined_df)} samples")
                                else:
                                    combined_df.to_csv(output_file, index=False, mode='a', header=False)
                                    print(f"[SAVE] Appended {len(combined_df)} samples to file")

                                total_saved += len(combined_df)
                                accumulated_samples = []
                        pbar.set_postfix({
                            'Batch': batch_num,
                            'Valid': already_generated,
                            'Saved': total_saved,
                            'Retries': retry_count,
                            'Last_batch_valid': count,
                            'GPU_GB': f"{torch.cuda.memory_allocated() / 1024**3:.1f}" if torch.cuda.is_available() else "N/A"
                        })

                    del inputs, tokens, decoded
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                    retry_count += 1
                    if retry_count > 30 and already_generated == 0:
                        pbar.close()
                        raise RuntimeError("[ERROR] No valid samples generated after 30 attempts. Check model or prompt formatting.")
                except Exception as e:
                    print(f"[ERROR] Exception during generation: {e}")
                    if "CUDA out of memory" in str(e):
                        print("[ERROR] CUDA OOM detected. Attempting to clear cache and retry...")
                        torch.cuda.empty_cache()
                        gc.collect()
                        retry_count += 1
                        if retry_count > 5:
                            pbar.close()
                            raise RuntimeError("[ERROR] Too many retries due to OOM. Check model or reduce batch size.")
                    else:
                        pbar.close()
                        raise e
    if accumulated_samples:
        final_df = pd.concat(accumulated_samples, ignore_index=True)
        print(f"[INFO] Generation complete. Total samples: {len(final_df)}")
        final_df = final_df.replae("missing", np.nan)
        return final_df
    else:
        print("[WARN] No valid samples generated")
        return pd.DataFrame(columns=columns)

train_data.columns = [str(col).strip() for col in train_data.columns]

model_state = {
    "model": model,
    "tokenizer": tokenizer,
    "numeric_cols": None,
    "cat_cols": None,
    "time_cols": None,
    "float_cols": None,
    "int_cols": None,
    "mixed_numeric_cols": None,
    "always_missing_cols": None,
    "ip_cols": None,
    "conditional_col": None, 
    "conditional_col_distri": None, 
    "directory": "retraining_output",
    "epochs": 1,  
    "batch_size": 4,
    "train_data": train_data,
    "hyfd_result_path": result_path,
}
df = train_data.copy()
df["dDSb"] = df["dDSb"].fillna("missing")
unique_values = df["dDSb"].unique()
print(f"\nTHESE ARE TEH UNIQUE VALUES IN THE dDSb COLUMN: {unique_values}\n")

model_state = analyze_columns(df, model_state=model_state)
print(f"THE NGTH OD THE columns in model state IS {len(df.columns.tolist())}")

model_state["columns"] = df.columns.tolist()
print(f"\n[DEBUG] Model state columns: {model_state['columns']}")


feature_type_map = generate_column_type_map(model_state)





print("Model state initialized successfully.")

generated_df = generate_with_incremental_save(
    model_state=model_state,
    output_file="NEW_output_2.csv",
    n_samples=100,
    temperature=0.7,  # Reduced from 0.95 for faster convergence
    k=3,
    max_new_tokens = 300,
    device = device,
    new_approach = True,
    few_shot_prompt=2,

)
print(f"THIS IS THE COUNTER: {counter}")
generated_df.to_csv("100Samples.csv", index=False)
print("Saved output to NEW_output.csv")

print(generated_df)