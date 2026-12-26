import os
import math
import time
import random
import torch
import torch.nn as nn
from torch.nn import functional as F


batch_size = 16
block_size = 128
max_steps = 15000

eval_interval = 1000
eval_iters = 10

learning_rate = 1e-3
min_lr = 1e-4
warmup_steps = 200
weight_decay = 0.01
grad_clip = 1.0

n_embd = 192
n_head = 4
n_layer = 3
dropout = 0.1

checkpoint_file = "checkpoint.pt"
resume = True

device = "cuda" if torch.cuda.is_available() else "cpu"

if device == "cuda":
    torch.backends.cudnn.benchmark = True


with open("training_data.txt", "r", encoding="utf-8") as f:
    text = f.read()

if len(text) < 1000:
    raise ValueError(
        "training data is too short, add more text to training_data.txt"
    )

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])


def build_units(raw_text):
    lines = [ln.strip() for ln in raw_text.splitlines()]
    lines = [ln for ln in lines if ln]

    units = []
    i = 0
    while i < len(lines):
        if (
            lines[i].startswith("user:")
            and i + 1 < len(lines)
            and lines[i + 1].startswith("assistant:")
        ):
            units.append(lines[i] + "\n" + lines[i + 1])
            i += 2
        else:
            units.append(lines[i])
            i += 1
    return units


def split_units(units, val_ratio=0.1, seed=1337):
    qa_units = [u for u in units if u.startswith("user:")]
    text_units = [u for u in units if not u.startswith("user:")]

    text_units = list(text_units)
    random.Random(seed).shuffle(text_units)

    n_val = max(1, int(len(text_units) * val_ratio))
    val_units = text_units[:n_val]
    train_units = qa_units + text_units[n_val:]

    return train_units, val_units


train_units, val_units = split_units(build_units(text))

train_text = "\n".join(train_units) + "\n"
val_text = "\n".join(val_units) + "\n"

train_data = torch.tensor(encode(train_text), dtype=torch.long)
val_data = torch.tensor(encode(val_text), dtype=torch.long)

if len(train_data) <= block_size or len(val_data) <= block_size:
    raise ValueError(
        "train or validation data is shorter than block_size, "
        "add more data or lower block_size"
    )


def get_batch(split):
    data = train_data if split == "train" else val_data

    ix = torch.randint(
        0,
        len(data) - block_size,
        (batch_size,)
    )

    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])

    return x.to(device), y.to(device)


def make_eval_batches(split, num_batches, seed=1234):
    data = train_data if split == "train" else val_data
    gen = torch.Generator().manual_seed(seed)
    ix = torch.randint(0, len(data) - block_size, (num_batches,), generator=gen)

    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])

    return x.to(device), y.to(device)


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)

        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)

        out = wei @ v

        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()

        self.heads = nn.ModuleList([
            Head(head_size) for _ in range(num_heads)
        ])

        self.proj = nn.Linear(
            num_heads * head_size,
            n_embd
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat(
            [h(x) for h in self.heads],
            dim=-1
        )

        out = self.dropout(self.proj(out))

        return out


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()

        head_size = n_embd // n_head

        self.sa = MultiHeadAttention(
            n_head,
            head_size
        )

        self.ffwd = FeedForward(n_embd)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))

        return x


class LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.token_embedding_table = nn.Embedding(
            vocab_size,
            n_embd
        )

        self.position_embedding_table = nn.Embedding(
            block_size,
            n_embd
        )

        self.blocks = nn.Sequential(*[
            Block(n_embd, n_head)
            for _ in range(n_layer)
        ])

        self.ln_f = nn.LayerNorm(n_embd)

        self.lm_head = nn.Linear(
            n_embd,
            vocab_size,
            bias=False
        )

        self.lm_head.weight = self.token_embedding_table.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)

        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )

        x = tok_emb + pos_emb

        x = self.blocks(x)
        x = self.ln_f(x)

        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape

            logits = logits.reshape(B * T, C)
            targets = targets.reshape(B * T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]

            logits, loss = self(idx_cond)

            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)

            idx_next = torch.multinomial(
                probs,
                num_samples=1
            )

            idx = torch.cat(
                (idx, idx_next),
                dim=1
            )

        return idx


eval_batches = {
    "train": make_eval_batches("train", eval_iters),
    "val": make_eval_batches("val", eval_iters),
}


@torch.no_grad()
def estimate_loss():
    model.eval()

    out = {}

    for split in ["train", "val"]:
        X, Y = eval_batches[split]
        losses = []

        for i in range(0, len(X), batch_size):
            logits, loss = model(X[i:i + batch_size], Y[i:i + batch_size])
            losses.append(loss.item())

        out[split] = sum(losses) / len(losses)

    model.train()

    return out


def current_config():
    return {
        "vocab_size": vocab_size,
        "chars": chars,
        "n_embd": n_embd,
        "n_head": n_head,
        "n_layer": n_layer,
        "block_size": block_size,
        "dropout": dropout,
    }


def save_checkpoint(model, optimizer, iteration, losses, done=False):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iteration": iteration,
        "train_loss": losses["train"],
        "val_loss": losses["val"],
        "config": current_config(),
        "done": done,
    }

    torch.save(checkpoint, checkpoint_file)

    print("checkpoint saved:", iteration)


def load_checkpoint(model, optimizer):
    if not resume or not os.path.exists(checkpoint_file):
        print("no checkpoint found, starting from zero")
        return 0, float("inf"), False

    try:
        checkpoint = torch.load(
            checkpoint_file,
            map_location=device,
            weights_only=False
        )

        if checkpoint.get("config") != current_config():
            print("checkpoint does not match the settings or data, starting from zero")
            return 0, float("inf"), False

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        iteration = checkpoint["iteration"]
        best_val = checkpoint.get("val_loss", float("inf"))
        done = checkpoint.get("done", False)

        print("checkpoint loaded")
        print("starting step:", iteration)

        return iteration, best_val, done

    except (RuntimeError, KeyError, ValueError) as e:
        print("old checkpoint is not compatible")
        print("starting a new training")
        print("detail:", e)

        return 0, float("inf"), False


def get_lr(step):
    if step < warmup_steps:
        return learning_rate * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (learning_rate - min_lr) * (1 + math.cos(math.pi * ratio))


if __name__ == "__main__":
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        print("gpu:", props.name)
        print(f"vram: {props.total_memory / 1024**3:.1f} GB")

    print("device:", device)
    print("total character:", len(text))
    print("vocabulary:", vocab_size)
    print("train:", len(train_data))
    print("validation:", len(val_data))

    torch.manual_seed(1337)

    model = LanguageModel().to(device)

    print("parameters:", sum(p.numel() for p in model.parameters()))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=(0.9, 0.95)
    )

    iteration, best_val, done = load_checkpoint(model, optimizer)

    if done or iteration >= max_steps:
        print("training is already finished, delete checkpoint.pt to train again")
        print("or set resume = False in train.py")
        raise SystemExit(0)

    start_time = time.time()

    print("\ntraining started\n")

    last_losses = estimate_loss()

    print(
        f"start | "
        f"train: {last_losses['train']:.4f} | "
        f"val: {last_losses['val']:.4f}"
    )

    while iteration < max_steps:
        lr = get_lr(iteration)
        for group in optimizer.param_groups:
            group["lr"] = lr

        xb, yb = get_batch("train")

        logits, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        iteration += 1

        if iteration % eval_interval == 0 or iteration == max_steps:
            last_losses = estimate_loss()

            elapsed = int(time.time() - start_time)

            print(
                f"step {iteration} | "
                f"train: {last_losses['train']:.4f} | "
                f"val: {last_losses['val']:.4f} | "
                f"lr: {lr:.2e} | "
                f"time: {elapsed}s"
            )

            save_checkpoint(
                model,
                optimizer,
                iteration,
                last_losses,
                done=(iteration >= max_steps)
            )

    print("\ntraining finished")
    print("total steps:", iteration)
    print("train loss:", last_losses["train"])
    print("validation loss:", last_losses["val"])
    print("device:", device)
