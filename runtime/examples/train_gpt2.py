import torch
from transformers import GPT2LMHeadModel
from shv import prepare_gpt2, make_optimizer, GPT2Trainer

def main():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="sdpa").to(device="cuda", dtype=torch.float32)
    prepare_gpt2(model)
    trainer = GPT2Trainer(model, make_optimizer(model), microbatch=8, mode="SINK")
    ids = torch.randint(0, 50257, (32, 512), device="cuda")
    print(trainer.step(ids))

if __name__ == "__main__":
    main()
