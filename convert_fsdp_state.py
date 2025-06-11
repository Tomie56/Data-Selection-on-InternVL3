import os
from accelerate import Accelerator
import torch
from transformers import AutoModelForCausalLM
from torch.optim import AdamW
from accelerate.utils import DummyOptim
import argparse
import yaml

parser = argparse.ArgumentParser()
parser.add_argument("--config_file", type=str)
args = parser.parse_args()
with open(args.config_file, "r") as config_f:
    config = yaml.safe_load(config_f)
accelerator = Accelerator(mixed_precision="bf16")  # 会自动读取 accelerate config
raw_model = AutoModelForCausalLM.from_pretrained(
    "/mnt/lustre/magpie/Qwen/Qwen3-8B",
    torch_dtype=torch.bfloat16,
    device_map="cpu",
    cache_dir=os.environ["HF_HOME"],
)
optimizer = AdamW(params=raw_model.parameters(), lr=float(config["train_args"]["lr"]))
# optimizer = DummyOptim(params=raw_model.parameters())
# model = AutoModelForCausalLM.from_pretrained("/mnt/lustre/magpie/Qwen/Qwen3-8B")
# optimizer = AdamW(params=model.parameters())
# optimizer.zero_grad()
model, optimizer = accelerator.prepare(raw_model, optimizer)

accelerator.save_state(config["warm_up_path"])