from collections import defaultdict
from pathlib import Path
import argparse
import random
import os
from datetime import datetime
from typing import Dict, Tuple

import numpy as np
import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import DummyOptim
from datasets import Dataset, load_from_disk, load_dataset
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from utils import PartialMaskTokenizer, reformat_to_chat

def get_dataloaders(
    accelerator: Accelerator,
    train_args: Dict[str, any],
    eval_args: Dict[str, any],
    tokenizer_path: str,
) -> Tuple[DataLoader, DataLoader, Dataset]:
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, cache_dir=os.environ["HF_HOME"]
    )

    partialMaskTokenizer = PartialMaskTokenizer(tokenizer, max_length=1024)
    partialMaskTokenizer.format_tokenizer()
    tokenizer = partialMaskTokenizer.tokenizer

    # get train_dataloader
    # raw_train_dataset = load_from_disk(train_args["data_path"])
    # raw_train_dataset = load_dataset(
    #         'json',
    #         'default',
    #         data_dir=train_args["data_path"],
    #         split='test',
    #         cache_dir=os.environ["HF_HOME"],
    #         revision='main',
    #         num_proc=os.cpu_count(),
    #     )
    raw_train_dataset = load_dataset(
            'json',
            data_files=train_args["data_path"],
            split='train',
            cache_dir=os.environ["HF_HOME"],
            revision='main',
            num_proc=os.cpu_count(),
        )
    train_dataset = Dataset.from_dict(
        {
            "instruction": [
                ins
                for ins in raw_train_dataset["prompt"]
                for _ in range(train_args["num_gpus"])
            ],
            "response": [
                res
                for res in raw_train_dataset["output"]
                for _ in range(train_args["num_gpus"])
            ],
        }
    )
    # accelerator.print("original train dataset:\n")
    # for i in range(len(train_dataset)):
    #     accelerator.print(train_dataset[i])
    # train_dataset = train_dataset.shuffle(seed=42)
    # accelerator.print("train dataset after shuffle:\n")
    # for i in range(len(train_dataset)):
    #     accelerator.print(train_dataset[i])
    train_dataset = Dataset.from_dict(
        {
            "messages": reformat_to_chat(
                input=train_dataset["instruction"], output=train_dataset["response"]
            )
        }
    )
    with accelerator.main_process_first():
        tokenized_train_dataset = train_dataset.map(
            partialMaskTokenizer.preprocess,
            fn_kwargs={"mask_inputs": True, "add_generation_prompt": False},
            batched=True,
        )

    tokenized_train_dataset.set_format("torch")

    train_dataloader = DataLoader(tokenized_train_dataset, batch_size=1, shuffle=False)

    # get eval dataloaders
    eval_dataloaders = {}
    for eval_name, eval_path_split in eval_args["eval_dataset_paths"].items():
        # eval_dataset = load_from_disk(eval_path)
        eval_dataset = load_dataset(
            eval_path_split["path"],
            name=eval_path_split["name"] if "name" in eval_path_split else None,
            split=eval_path_split["split"]
        )
        eval_dataset = eval_dataset.shuffle(seed=42).select(range(min(eval_args["eval_nums"], len(eval_dataset))))
        eval_dataset = Dataset.from_dict(
            {
                "messages": reformat_to_chat(
                    input=eval_dataset[eval_path_split["instruction_col"]], output=eval_dataset[eval_path_split["response_col"]]
                )
            }
        )
        with accelerator.main_process_first():
            tokenized_eval_dataset = eval_dataset.map(
                partialMaskTokenizer.preprocess,
                fn_kwargs={"mask_inputs": True, "add_generation_prompt": False},
                batched=True,
            )

        tokenized_eval_dataset.set_format("torch")

        eval_dataloaders[eval_name] = DataLoader(
            tokenized_eval_dataset, batch_size=eval_args["batch_size"], shuffle=False
        )

    return train_dataloader, eval_dataloaders, raw_train_dataset


def one_step_train(
    model: AutoModelForCausalLM,
    optimizer: AdamW,
    accelerator: Accelerator,
    data_encodings: Dict[str, torch.Tensor],
    eval_dataloaders: Dict[str, DataLoader],
    step: int,
    avg_loss_before: Dict[str, float],
) -> Dict[str, float]:
    model.train()
    optimizer.zero_grad()
    data_encodings = {
        k: v.unsqueeze(0) if v.ndim == 1 else v
        for k, v in data_encodings.items()
        if k in ["input_ids", "attention_mask", "labels"]
    }
    outputs = model(**data_encodings)
    loss = outputs.loss
    loss = loss / accelerator.num_processes
    # if accelerator.is_local_main_process:
    #     print(f"{accelerator.device} loss: {loss:.10f}")
    # accelerator.print("train loss: ", loss.item())
    # print(f"train loss {loss.item()} on device {accelerator.device}")
    accelerator.backward(loss)
    optimizer.step()
    optimizer.zero_grad()

    # eval
    model.eval()
    total_loss = 0
    avg_loss_after = {}
    for eval_name, eval_dataloader in eval_dataloaders.items():
        for index, batch in tqdm(
            enumerate(eval_dataloader),
            total=len(eval_dataloader),
            desc=f"Evaluating {eval_name}",
            disable=not accelerator.is_local_main_process,
        ):
            batch = {
                k: v.unsqueeze(0) if v.ndim == 1 else v
                for k, v in batch.items()
                if k in ["input_ids", "attention_mask", "labels"]
            }
            with torch.no_grad():
                outputs = model(**batch)
            loss = outputs.loss
            loss = accelerator.gather(loss).mean()
            total_loss += loss.item()
        avg_loss_after[eval_name] = total_loss / len(eval_dataloader)
        accelerator.print(f"eval loss after one step train for {eval_name}: {avg_loss_after[eval_name]}")
        accelerator.print(f"eval loss diff for {eval_name}: {avg_loss_after[eval_name] - avg_loss_before[eval_name]}")
    return avg_loss_after


def collect_local_data_influence(config: Dict[str, any], part_id: int) -> None:
    set_seed(42)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    torch.backends.cudnn.deterministic = True

    accelerator = Accelerator(mixed_precision="bf16")
    accelerator.print(
        f"datetime: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True
    )

    raw_model = AutoModelForCausalLM.from_pretrained(
        config["model_name_or_path"],
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        cache_dir=os.environ["HF_HOME"],
    )
    optimizer = AdamW(params=raw_model.parameters(), lr=float(config["train_args"]["lr"]))
    model, optimizer = accelerator.prepare(raw_model, optimizer)

    train_args, eval_args, tokenizer_path = (
        config["train_args"],
        config["eval_args"],
        config["model_name_or_path"],
    )
    train_dataloader, eval_dataloaders, raw_train_dataset = get_dataloaders(
        accelerator, train_args, eval_args, tokenizer_path
    )

    train_dataloader = accelerator.prepare(
        train_dataloader
    )

    for eval_name, eval_dataloader in eval_dataloaders.items():
        eval_dataloaders[eval_name] = accelerator.prepare(
            eval_dataloader
        )
    
    pre_loaded_fsdp_shard_state_dict = {"model": None}
    accelerator.load_state(config["warm_up_path"], pre_loaded_fsdp_shard_state_dict=pre_loaded_fsdp_shard_state_dict)
    print(f"pre_loaded_fsdp_shard_state_dict: {pre_loaded_fsdp_shard_state_dict}")

    # obtain baseline reference loss
    model.eval()
    avg_loss_before = {}
    for eval_name, eval_dataloader in eval_dataloaders.items():
        total_loss = 0
        avg_loss_before[eval_name] = 0
        for index, batch in tqdm(
            enumerate(eval_dataloader),
            total=len(eval_dataloader),
            desc=f"Evaluating {eval_name}",
            disable=not accelerator.is_local_main_process,
        ):
            batch = {
                k: v.unsqueeze(0) if v.ndim == 1 else v
                for k, v in batch.items()
                if k in ["input_ids", "attention_mask", "labels"]
            }
            with torch.no_grad():
                outputs = model(**batch)
            loss = outputs.loss
            loss = accelerator.gather(loss).mean()
            total_loss += loss.item()
        avg_loss_before[eval_name] = total_loss / len(eval_dataloader)
        accelerator.print(f"baseline reference loss for {eval_name}: {avg_loss_before[eval_name]}")
        # Write the baseline reference loss to a file
        baseline_ref_loss_path = os.path.join(
            Path(config["train_args"]["data_path"]).parent, f"baseline_ref_loss_{part_id:04d}_{eval_name}_{datetime.now().strftime('%Y-%m-%d')}.txt"
        )
        os.makedirs(Path(baseline_ref_loss_path).parent, exist_ok=True)
        print(f"baseline reference loss path for {eval_name}: {baseline_ref_loss_path}")
        
        with open(baseline_ref_loss_path, "w") as f:
            f.write(f"{avg_loss_before[eval_name]}")
    
    # release torch memory
    del loss, outputs, batch, total_loss
    torch.cuda.empty_cache()

    loss_paths = {}
    for eval_name in eval_dataloaders.keys():
        loss_paths[eval_name] = os.path.join(
            Path(config["train_args"]["data_path"]).parent, f"loss_{part_id:04d}_{eval_name}_{datetime.now().strftime('%Y-%m-%d')}.txt"
        )
        os.makedirs(Path(loss_paths[eval_name]).parent, exist_ok=True)

    @accelerator.on_main_process
    def write_loss_to_file(loss_paths: Dict[str, str], loss: Dict[str, float]):
        for eval_name, loss_value in loss.items():
            with open(loss_paths[eval_name], "a") as f:
                f.write(f"{loss_value}\n")
                f.flush()

    score_list = defaultdict(list)
    for step, batch in tqdm(
        enumerate(train_dataloader),
        total=len(train_dataloader),
        desc="Training",
        disable=not accelerator.is_local_main_process,
    ):
        accelerator.print(f"..........train batch: {step}...........")
        t1 = datetime.now()
        loss = one_step_train(
            model, optimizer, accelerator, batch, eval_dataloaders, step, avg_loss_before
        )
        # accelerator.print(
        #     f"Epoch {epoch}, Step {step}, Loss on {accelerator.device}: {loss}"
        # )
        write_loss_to_file(loss_paths, loss)
        for eval_name, loss_value in loss.items():
            score_list[eval_name].append(loss_value)
        # accelerator.print(f"score_list: {score_list}")
        optimizer.state = defaultdict(dict)
        accelerator.load_state(config["warm_up_path"], pre_loaded_fsdp_shard_state_dict=pre_loaded_fsdp_shard_state_dict)
        t2 = datetime.now()
        accelerator.print(f"time taken: {(t2 - t1).total_seconds()}")
    # print(score_list)
    for eval_name, score_list_value in score_list.items():
        raw_train_dataset = raw_train_dataset.add_column(eval_name, score_list_value)
    raw_train_dataset.to_json(config["scores_dataset_path"], lines=True, orient="records", force_ascii=False)
    accelerator.end_training()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", type=str)
    parser.add_argument("--part_id", type=int)
    args = parser.parse_args()
    with open(args.config_file, "r") as config_f:
        config = yaml.safe_load(config_f)
        config["train_args"]["data_path"] = os.path.join(config["train_args"]["data_path"], f"part_{args.part_id:04d}.jsonl")
        config["scores_dataset_path"] = os.path.join(config["scores_dataset_path"], f"part_{args.part_id:04d}_results_{datetime.now().strftime('%Y-%m-%d')}.jsonl")
        collect_local_data_influence(config, args.part_id)
