import os
from accelerate import Accelerator
import torch
from transformers import AutoModelForCausalLM
from torch.optim import AdamW
from accelerate.utils import DummyOptim

accelerator = Accelerator(mixed_precision="bf16")  # 会自动读取 accelerate config
raw_model = AutoModelForCausalLM.from_pretrained(
    "/mnt/lustre/magpie/Qwen/Qwen3-8B",
    torch_dtype=torch.bfloat16,
    device_map="cpu",
    cache_dir=os.environ["HF_HOME"],
)
optimizer = AdamW(params=raw_model.parameters())
# optimizer = DummyOptim(params=raw_model.parameters())
# model = AutoModelForCausalLM.from_pretrained("/mnt/lustre/magpie/Qwen/Qwen3-8B")
# optimizer = AdamW(params=model.parameters())
# optimizer.zero_grad()
model, optimizer = accelerator.prepare(raw_model, optimizer)

accelerator.save_state("/mnt/lustre/ryh_projects/Montessori-Instruct/Qwen3-8B-fsdp2")