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
from training_utilities import *
from format_utilities import *
from Infer_BEST_CANDIDATE_KEY import enhanced_infer_best_candidate_key_semantic
import llama_stack
from llama_stack import LlamaStackAsLibraryClient
from peft import PeftModel
import networkx as nx
import ast
from sklearn.model_selection import train_test_split
from typing import List, Union
from torch.utils.data import DataLoader
def _seed_worker(_):
        worker_seed = torch.initial_seed() % 2**32
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
        torch.cuda.manual_seed_all(worker_seed)
        
class RandomConditionalColumnCallback(TrainerCallback):
    def __init__(self, model_state: dict, df: pd.DataFrame, allowed_columns: list[str] = None):
        self.model_state = model_state
        self.df = df
        self.allowed_columns = allowed_columns or df.columns.tolist()

    def on_epoch_end(self, args, state, control, **kwargs):
        new_col = random.choice(self.allowed_columns)
        self.model_state["conditional_col"] = new_col
        col_data = self.df[new_col]

        if np.issubdtype(col_data.dtype, np.number):
            self.model_state["conditional_col_dist"] = col_data.to_list()
        else:
            dist = col_data.dropna().value_counts(normalize=True).to_dict()
            self.model_state["conditional_col_dist"] = dist

        print(f"[CALLBACK] Changed conditional column to: {new_col}")
        return control

class ModestTrainer(Trainer):
    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")
        data_collator = self.data_collator
        train_dataset = (
            self.train_dataset
        ) 
        train_sampler = self._get_train_sampler()

        return DataLoader(
            train_dataset,
            batch_size=self._train_batch_size,
            sampler=train_sampler,
            collate_fn=data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            worker_init_fn=_seed_worker,
        )

class CausalLMDataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        batch = self.tokenizer.pad(
            features,
            padding=True,
            return_tensors="pt"
        )
        batch["labels"] = batch["input_ids"].clone()
        return batch


def hyfd_file_to_fd_csv(hyfd_path, dataset_path, output_csv, confidence=1.0):
    print(f"[INFO] Converting HYFD file '{hyfd_path}' to functional dependency CSV '{output_csv}'")
    if not os.path.exists(hyfd_path):
        raise FileNotFoundError(f"HYFD file not found: {hyfd_path}")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset CSV not found: {dataset_path}")
    print(f"[INFO] Reading HYFD file: {hyfd_path}")
    with open(hyfd_path, "r") as f:
        try:
            hyfd_result = ast.literal_eval(f.read())
        except Exception as e:
            raise ValueError(f"Failed to parse HYFD file as a list of [lhs, rhs] pairs: {e}")
    
    df = pd.read_csv(dataset_path, delimiter=",")
    column_names = list(df.columns)
    print(f"[INFO] Dataset columns: {column_names}")
    print(f"[INFO] Number of columns in dataset: {len(column_names)}")

    rows = []
    for lhs_indices, rhs_indices in hyfd_result:
        lhs_cols = [column_names[i] for i in lhs_indices]
        for rhs_idx in rhs_indices:
            rhs_col = column_names[rhs_idx]
            rows.append([str(lhs_cols), rhs_col, confidence])
    
    fd_df = pd.DataFrame(rows, columns=["lhs", "rhs", "confidence"])
    fd_df.to_csv(output_csv, index=False, header=False)
    print(f"[INFO] Functional dependency CSV saved to: {output_csv}")
    return fd_df

def sample_dataframe(df: pd.DataFrame, label_col: str = "Label", max_total_rows: int = 2000) -> pd.DataFrame:
    df = df[df[label_col].notna()]
    benign = df[df[label_col] == "Benign"]
    attacks = df[df[label_col] != "Benign"]
    sample_size = min(len(benign), len(attacks), max_total_rows // 2)
    print(f"[INFO] Sampling {sample_size} benign and {sample_size} malicious rows")

    sampled_benign = benign.sample(n=sample_size, random_state=42)
    sampled_attacks = attacks.sample(n=sample_size, random_state=42)

    balanced_df = pd.concat([sampled_benign, sampled_attacks])
    
    return balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

  


def load_data(file_path: str, sample_size: int = 2000, random_state: int = 42) -> pd.DataFrame:
    """Load data from CSV or Excel file and sample specified number of rows."""
    print(f"[INFO] Loading data from {file_path}")
    ext = os.path.splitext(file_path)[-1].lower()
    if ext in [".xlsx", ".xls"]:
        data = pd.read_excel(file_path)
    else:
        data = pd.read_csv(file_path)
    
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Data must be a pandas DataFrame")
    
    data.columns = [str(col).strip() for col in data.columns]
    print(f"[INFO] Loaded data with shape: {data.shape}")
    
    if len(data) > sample_size:
        print(f"[INFO] Sampling {sample_size} random rows from {len(data)} total rows")
        data = data.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
        print(f"[INFO] Sampled data shape: {data.shape}")
    else:
        print(f"[INFO] Dataset has {len(data)} rows, using all data")
    
    return data

def _sort_by_information_content(df: pd.DataFrame, columns: List) -> List:
    stats = []
    for col in columns:
        if col in df.columns:
            col_data = df[col].dropna()
            missing_ratio = 1 - len(col_data) / len(df)
            
            if len(col_data) > 0:
                value_counts = col_data.value_counts(normalize=True)
                entropy = -sum(p * np.log2(p) for p in value_counts if p > 0)
            else:
                entropy = 0
            stats.append((col, missing_ratio, entropy))
    
    sorted_stats = sorted(stats, key=lambda x: (x[1], -x[2]))
    return [col for col, _, _ in sorted_stats]


def create_functional_dependency_graph(df: pd.DataFrame, fd_file: str, 
                                     confidence_threshold: float = 0.99999,
                                     max_fds: int = 10000) -> List[Union[str, int]]:

    print(f"[INFO] Creating functional dependency graph from {fd_file}")
    try:
        fd_df = pd.read_csv(fd_file, names=["lhs", "rhs", "confidence"])
        initial_count = len(fd_df)
        fd_df["confidence"] = pd.to_numeric(fd_df["confidence"], errors='coerce')
        fd_df = fd_df.dropna(subset=["confidence"])
        fd_df = fd_df[fd_df["confidence"] >= confidence_threshold].head(max_fds)
        print(f"[INFO] Using {len(fd_df)} FDs out of {initial_count} (threshold: {confidence_threshold})")
    except Exception as e:
        print(f"[ERROR] Failed to load FD file: {e}")
        return list(df.columns) 

    G = nx.DiGraph()
    valid_columns = set(df.columns)
    
    for _, row in fd_df.iterrows():
        try:
            lhs_raw = row["lhs"]
            lhs = ast.literal_eval(lhs_raw)
            rhs = row["rhs"]
            
            if not all(col in valid_columns for col in lhs) or rhs not in valid_columns:
                continue
            
            if len(lhs) == 1:
                G.add_edge(lhs[0], rhs, type="simple", weight=row["confidence"])
            else:
                for attr in lhs:
                    G.add_edge(attr, rhs, type="complex", weight=row["confidence"])
                    
        except Exception as e:
            print(f"[WARNING] Skipping malformed FD: {row} - {e}")
            continue

    print(f"[INFO] Graph built with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")

    ordered_columns = _extract_column_order(G, df)
    
    connected_cols = set(G.nodes)
    unused_cols = [col for col in valid_columns if col not in connected_cols]
    
    if unused_cols:
        print(f"[INFO] Adding {len(unused_cols)} columns not involved in any FD")
        unused_cols = _sort_by_information_content(df, unused_cols)
        ordered_columns.extend(unused_cols)

    final_columns = [col for col in ordered_columns if col in valid_columns]
    print(f"[INFO] Final ordered columns: {len(final_columns)} / {len(df.columns)}")
    
    return final_columns


def _resolve_cycles(G: nx.DiGraph, df: pd.DataFrame) -> List:
    sccs = list(nx.strongly_connected_components(G))
    condensed = nx.condensation(G, scc=sccs)
    ordered_columns = []
    for node in nx.topological_sort(condensed):
        members = list(condensed.nodes[node]['members'])
        if len(members) > 1:
            ordered_columns.extend(_sort_by_information_content(df, members))
        else:
            ordered_columns.extend(members)
    return ordered_columns

def _extract_column_order(G: nx.DiGraph, df: pd.DataFrame) -> List:    
    if nx.is_directed_acyclic_graph(G):
        print("[INFO] Dependency graph is acyclic. Using topological sort.")
        return list(nx.topological_sort(G))
    else:
        print("[INFO] Dependency graph has cycles. Using SCC-based resolution...")
        return _resolve_cycles(G, df)



    

def create_tokenize_fn(tokenizer, max_length=512):
    def tokenize_fn(example):
        return tokenizer(
            example["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
    return tokenize_fn


def initialize_model(
        llm: str,
        directory: str = "trainer",
        epochs: int = 2,
        batch_size: int = 32,
        finetuning: str = "",
        file_path: str = None,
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
        "float_cols": None,
        "int_cols": None,
        "mixed_numeric_cols": None,
        "cat_cols": None,
        "ip_cols": None,
        "time_cols": None,
        "always_missing_cols": None,
        "conditional_col": None,
        "conditional_col_dist": None,
        "file_path": file_path
    }
    
    bnb_config = None

    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B", use_auth_token=True)
    if tokenizer.pad_token is None:
        print("[INFO] Tokenizer has no pad token. Assigning eos_token as pad_token...")
        tokenizer.pad_token = tokenizer.eos_token
    special_tokens = {
        'additional_special_tokens': ['<start>', '<end>', '<missing>', '<ip>', '</ip>']
    }
    num_added_tokens = tokenizer.add_special_tokens(special_tokens)
    
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[INFO] GPU Memory: {total_memory:.1f} GB")

        if finetuning == "qlora":
            print("[INFO] QLoRA selected - using 4-bit quantization...")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
        elif finetuning == "lora":
            print("[INFO] Using LoRA - using 8-bit quantization...")
            bnb_config = BitsAndBytesConfig(                                
                load_in_8bit=True
            )
        else:
            print("[INFO] Setting up 8-bit quantization...")
            bnb_config = BitsAndBytesConfig(
                load_in_8bit=True
            )
    
    model_state["peft_type"] = finetuning if finetuning in ["lora", "qlora"] else None

    print("[INFO] Loading pre-trained model...")
    if bnb_config:
        model = AutoModelForCausalLM.from_pretrained(
            llm,
            quantization_config=bnb_config,
            device_map="auto" if torch.cuda.is_available() else None,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            llm,
            torch_dtype=torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )
    old_vocab_size = model.get_input_embeddings().weight.shape[0]
    model.resize_token_embeddings(len(tokenizer))
    new_vocab_size = model.get_input_embeddings().weight.shape[0]
    print(f"[INFO] Resized embeddings: {old_vocab_size} -> {new_vocab_size}")

    if torch.cuda.is_available() and not hasattr(model, 'hf_device_map'):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        print(f"[INFO] Model moved to {device}")
    
    if finetuning in ["lora", "qlora"]:
        print(f"[INFO] Setting up {'QLoRA' if finetuning == 'qlora' else 'LoRA'} fine-tuning...")
        model_type = getattr(model.config, "model_type", None)
        if model_type == "gpt2":
            lora_target_modules = ["c_attn"]
        elif model_type == "llama":
            lora_target_modules = ["q_proj", "v_proj"]
        elif model_type == "bloom":
            lora_target_modules = ["query_key_value"]
        else:
            lora_target_modules = ["q_proj", "v_proj"] 

        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=lora_target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )

        if finetuning in ["lora", "qlora"] and bnb_config:
            model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, lora_config)
        print("[INFO] Trainable parameters:")
        model.print_trainable_parameters()

    model_state.update({
        "tokenizer": tokenizer,
        "model": model,
    })

    if torch.cuda.is_available():
        print(f"[INFO] GPU memory after model loading: {torch.cuda.memory_allocated() / 1024**3:.1f} GB")

    return model_state




def fit_memory_efficient(
        model_state: dict,
        data: tp.Union[pd.DataFrame, np.ndarray],
        column_names: tp.Optional[tp.List[str]] = None,
        conditional_col: tp.Optional[str] = None,
        resume_from_checkpoint: tp.Union[bool, str] = False
) -> Trainer:
    print("[INFO] Preparing training data...")

    if isinstance(data, pd.DataFrame):
        df = data
    else:
        raise TypeError("Data must be a pandas DataFrame")
    
    model_state["conditional_col"] = conditional_col if conditional_col else df.columns[-1]
    
    print(f"\n[INFO] Time columns: {model_state['time_cols']}")
    print(f"\n[INFO] Numeric columns: {model_state['num_cols']}")
    print(f"\n[INFO] IP columns: {model_state['ip_cols']}")
    print(f"\n[INFO] Categorical columns: {model_state['cat_cols']}")

    col = model_state["conditional_col"]
    col_data = df[col]
    if np.issubdtype(df[col].dtype, np.number):
        model_state["conditional_col_dist"] = df[col].to_list()
    else:
        try:
            dist = col_data.dropna().value_counts(normalize=True).to_dict()
            if not dist:
                raise ValueError(f"Conditional column '{col}' has no usable categorical values.")
            model_state["conditional_col_dist"] = dist
        except Exception as e:
            print(f"\n[DEBUG] Failed to process conditional column '{col}'")
            print(f"  - Data type: {df[col].dtype}")
            print(f"  - Number of non-null values: {df[col].notna().sum()}")
            print(f"  - Number of unique non-null values: {df[col].dropna().nunique()}")
            print(f"  - Sample of unique values: {df[col].dropna().unique()[:10]}")
            print(f"  - Value counts (if any):\n{df[col].dropna().value_counts().head(10)}")
            raise TypeError(f"Conditional column '{col}' is not suitable for training: {e}")
    training_args = TrainingArguments(
        output_dir=model_state["directory"],
        logging_dir=f"{model_state['directory']}/logs",
        report_to=[],
        logging_strategy="steps",
        logging_steps=50, 
        save_strategy="epoch",  
        save_total_limit=3,
        num_train_epochs=model_state["epochs"],
        per_device_train_batch_size=model_state["batch_size"],
        per_device_eval_batch_size=model_state["batch_size"],
        fp16=True,
        bf16=False,  
        gradient_accumulation_steps=2, 
        dataloader_num_workers=2 if torch.cuda.is_available() else 0,  
        gradient_checkpointing=True,
        dataloader_pin_memory=torch.cuda.is_available(),  
        remove_unused_columns=False,
        warmup_steps=10, 
        learning_rate=2e-4,  
        weight_decay=0.01,
        max_grad_norm=1.0,
        **model_state["train_hyperparameters"],
    )

    print("[INFO] Memory-efficient tokenization...")
    batch_size = 200
    max_length = 512
    print(f"[INFO] Using tokenization batch size: {batch_size}")
    
    formatted_rows, skipped_rows = format_dataframe_rows(df, float_precision=None, model_state=model_state)

    print(f"\n THESE ARE THE FORMATTED ROWS: {formatted_rows[:3]}")

    for row in formatted_rows:
        for part in row.split(','):
            match = re.match(r".+?\((.+?)/(.+?)\) is (.+)", part.strip())
            if match:
                col_type, val_type, val = match.groups()
                if col_type == "int_col" and val_type == "float":
                    print(f"Mismatch: {part}")

    hf_dataset = Dataset.from_dict({"text": formatted_rows})
    
    print("[INFO] Tokenizing dataset using map()...")
    tokenize_fn = create_tokenize_fn(model_state["tokenizer"], max_length)
    tokenized_dataset = hf_dataset.map(tokenize_fn, batched=True, remove_columns=["text"])
    train_dataset = tokenized_dataset

    print(f"[INFO] Training dataset size: {len(train_dataset)}")
    print("THIS IS THE TRAIN DATASET: ", train_dataset[0:3])

    callbacks = []
    callback = RandomConditionalColumnCallback(
            model_state=model_state,
            df=data,
            allowed_columns=model_state["columns"]
        )
    callbacks.append(callback)

    model_trainer = ModestTrainer(
        model=model_state["model"],
        args=training_args,
        train_dataset=tokenized_dataset,
        tokenizer=model_state["tokenizer"],
        data_collator=CausalLMDataCollator(model_state["tokenizer"]),
        callbacks=callbacks
    )

    print("[INFO] Starting training...")
    if torch.cuda.is_available():
        print(f"[INFO] GPU memory before training: {torch.cuda.memory_allocated() / 1024**3:.1f} GB")

    clear_memory()

    start_time = time.time()
    model_trainer.train()
    end_time = time.time()

    training_time = end_time - start_time
    print(f"[INFO] Training completed in {training_time:.2f} seconds ({training_time/60:.2f} minutes)")

    if torch.cuda.is_available():
        print(f"[INFO] GPU memory after training: {torch.cuda.memory_allocated() / 1024**3:.1f} GB")
    
    if isinstance(model_state["model"], PeftModel):
        print("[INFO] Saving only LoRA/QLoRA adapter weights...")
        model_state["model"].save_pretrained(model_state["directory"])
    else:
        print("[INFO] Saving full model...")
        model_state["model"].save_pretrained(model_state["directory"])

    model_state["tokenizer"].save_pretrained(model_state["directory"])

    return model_trainer


def main():
    print("CUDA available:", torch.cuda.is_available())
    print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")
    
    file_path = "SYNFlood1REAL.csv"
    
    data = pd.read_csv(file_path, delimiter=";")

    print(data.head(10))

    non_empty_data = data.dropna(axis=1, how='all')


    cleaned_data = non_empty_data.loc[:, non_empty_data.nunique(dropna=False) > 1]

    print(cleaned_data.head(10))
    cleaned_data.to_csv("cleaned_data.csv", index=False)
    #the names have to be the same
    file_path1 = "cleaned_data.csv"
    #use the the same file you applied the hyfd algorithm to (we use d the lean version here for that very reason)
    fd_df = hyfd_file_to_fd_csv(
        hyfd_path="/home/user/cpadilla/json/SYNFlood1-20250801231707.json",
        dataset_path=file_path1,
        output_csv="cleaned_confidence1s.csv",
    )

    clean_ordered_columns = create_functional_dependency_graph(cleaned_data, "cleaned_confidence1s.csv")

    print(f"\n[INFO] Ordered columns based on functional dependencies: {clean_ordered_columns}\n")

    
    model_state = initialize_model(
        llm="meta-llama/Llama-3.1-8B",
        directory="TRAINER_2",
        epochs=4, 
        batch_size=32,
        finetuning="lora",
        file_path=file_path1
    )
    
    model_state = analyze_columns(cleaned_data, model_state)
    model_state["columns"] = clean_ordered_columns
    
    id_columns, contextual_columns = enhanced_infer_best_candidate_key_semantic(
        cleaned_data, 
        column_type_map=generate_column_type_map(model_state),
        cramer_threshold=0.3,
        use_statistical_scoring=True
    )
    print(f"[INFO] Inferred ID column: {id_columns}")
    print(f"[INFO] Inferred contextual columns: {contextual_columns}")

    required_columns = [id_columns] + contextual_columns
    missing_columns = [col for col in required_columns if col not in cleaned_data.columns]

    if missing_columns:
        print(f"[ERROR] Missing columns: {missing_columns}")
        print("Available columns:", cleaned_data.columns.tolist())
        raise ValueError("Column names don't match between code and data")
    
    new_merged_df = build_cross_table_training_data(
        cleaned_data,
        id_column=id_columns,
        contextual_columns=contextual_columns,
        sampling_strategy="None"
    )
    original_cols = cleaned_data.columns.tolist()
    final_cols = new_merged_df.columns.tolist()
    missing_cols = missing_cols = [col for col in original_cols if col not in final_cols]
    print(f"[WARN] Columns dropped during cross-table merge: {missing_cols}")

    ordered_cols_in_df = [col for col in clean_ordered_columns if col in new_merged_df.columns]
    new_merged_df = new_merged_df[ordered_cols_in_df]
    print(f"[INFO] New merged DataFrame shape: {new_merged_df.shape}")
    print(f"[INFO] New merged DataFrame columns: {new_merged_df.columns.tolist()}")
    print(f"[INFO] New merged DataFrame first 10 rows:\n{new_merged_df.head(10)}")
    print(f"[INFO] Cleaned data columns: {cleaned_data.columns.tolist()}")
    print(f"[INFO] New merged DataFrame columns: {new_merged_df.columns.tolist()}")
    print(cleaned_data.columns.tolist()== new_merged_df.columns.tolist())


    trainer = fit_memory_efficient(
        model_state=model_state,
        data=new_merged_df,
        conditional_col=None
  )
    
    print("[INFO] Training pipeline completed successfully!")
    return trainer, model_state


if __name__ == "__main__":
    trainer, model_state = main()