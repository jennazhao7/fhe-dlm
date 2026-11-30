"""Continue stage B on late states of the current student's 32-step sampler."""
import argparse
import json
from pathlib import Path

import torch

import plain_probe as pp
from e5_circuit import build_model

START = "ckpt/e1_bc256/stageB.pt"
LENGTH, STEPS, LATE = 256, 32, 16


def remask(completed, states, generator):
    """Keep the mask count of each real state and the original first token."""
    counts = (states == pp.MASK).sum(dim=1, keepdim=True)
    ranks = torch.rand(states.shape, generator=generator)
    ranks[:, 0] = 2.0
    mask = ranks.argsort(dim=1).argsort(dim=1) < counts
    return completed.masked_fill(mask, pp.MASK)


@torch.no_grad()
def build_pool(student, arm, refresh):
    blocks = []
    mask_rng = torch.Generator().manual_seed(400000 + refresh)
    for batch in range(8):
        late_states = []

        def record(remaining, x):
            if remaining <= LATE:
                late_states.append(x.detach().to('cpu', copy=True))

        seed = 200000 + refresh * 8 + batch
        completed = pp.sample(student, 8, LENGTH, STEPS, seed, observe_step=record).cpu()
        assert len(late_states) == LATE and (completed != pp.MASK).all()
        for state in late_states:
            if arm == "remask":
                state = remask(completed, state, mask_rng)
            blocks.append(state)
    return torch.cat(blocks)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm", choices=("late", "remask"))
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    pp.PIN0 = True
    torch.manual_seed(62221)
    batch_rng = torch.Generator().manual_seed(300001)
    teacher = pp.load_model(pp.DEV).requires_grad_(False)
    student, kd = build_model(START, "B", pp.DEV, exact_norm=True)
    names = list(student.named_parameters())
    constants = {id(p) for n, p in names if n.endswith((".b", "log_z", "log_c"))}
    groups = [{"params": [p for _, p in names if id(p) not in constants], "lr": 2e-5},
              {"params": [p for _, p in names if id(p) in constants], "lr": 2e-4}]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    warmup = 32
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i+1)/warmup, 1.0))
    metrics = {"arm": args.arm, "start": START, "optimizer_steps": 512, "batch_size": 8,
               "lr": 2e-5, "constant_lr": 2e-4, "warmup": warmup, "pool_refresh_every": 64,
               "paths_per_refresh": 64, "denoising_steps": STEPS, "last_steps": LATE,
               "history": []}
    # Use distinct states sampled without replacement in each refresh interval.
    for refresh in range(8):
        opt.zero_grad(set_to_none=True)
        pool = build_pool(student, args.arm, refresh)
        eligible = torch.where((pool == pp.MASK).any(dim=1))[0]
        selected = eligible[torch.randperm(len(eligible), generator=batch_rng)[:512]]
        if len(selected) != 512:
            raise ValueError("Insufficient partially masked states")
        kl_sum, count = 0.0, 0
        for indices in selected.split(8):
            x = pool[indices].to(pp.DEV)
            mask = x == pp.MASK
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                target = kd.fwd(teacher, x)[mask].log_softmax(-1)
            pred = kd.fwd(student, x)[mask].log_softmax(-1)
            loss = (target.exp() * (target - pred)).sum(-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            tokens = len(pred)
            kl_sum += float(loss.detach()) * tokens
            count += tokens
            del target, pred, loss
        record = {"step": 64 * (refresh+1), "masked_tokens": count, "masked_token_kl": kl_sum/count}
        metrics["history"].append(record)
        print(json.dumps(record), flush=True)
        (args.out / "train.json").write_text(json.dumps(metrics, indent=2))
    checkpoint = args.out / "stageB.tmp"
    torch.save(student.state_dict(), checkpoint)
    checkpoint.replace(args.out / "stageB.pt")


if __name__ == "__main__":
    main()
