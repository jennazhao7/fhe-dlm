"""Continue stage B on late states of the current student's 32-step sampler."""
import argparse
import json
from pathlib import Path

import torch

import plain_probe as pp
from e5_circuit import build_model
from decode_grid import fixedk

START = "ckpt/e1_bc256/stageB.pt"
LENGTH, STEPS, LATE = 256, 32, 16


@torch.no_grad()
def build_pool(student, args, refresh):
    blocks = []
    for batch in range(8):
        seed = args.base_seed + refresh * 8 + batch
        states = []
        if args.sampler == "ancestral":
            # Record pre-update inputs. Call zero selects the content token.
            forward = pp.forward_logits
            call = 0
            def collect(model, x):
                nonlocal call
                if call > 16:
                    states.append(x.detach().to("cpu", copy=True))
                call += 1
                return forward(model, x)
            pp.forward_logits = collect
            try:
                pp.sample(student, 8, LENGTH, 32, seed)
            finally:
                pp.forward_logits = forward
        else:
            def record(x):
                states.append(x.detach().to("cpu", copy=True))
            fixedk(student, 8, args.passes, 1.0, seed, observer=record)
            states = states[-(args.passes // 2):]
        assert len(states) == args.passes // 2
        blocks.extend(states)
    return torch.cat(blocks)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--start-step", type=int, required=True)
    ap.add_argument("--save-every", type=int, default=512)
    ap.add_argument("--sampler", choices=("ancestral","fixedk"), required=True)
    ap.add_argument("--passes", type=int, default=32)
    ap.add_argument("--base-seed", type=int, default=410000)
    ap.add_argument("--optimizer", type=Path, help="Restore optimizer and warmup when extending an overnight checkpoint")
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    if args.steps % 64 or args.save_every % 64 or args.steps < 64 or args.save_every < 64:
        ap.error("steps and save-every must be positive multiples of 64")
    args.out.mkdir(parents=True, exist_ok=False)
    pp.PIN0 = True
    torch.manual_seed(args.base_seed)
    batch_rng = torch.Generator().manual_seed(args.base_seed+80000)
    teacher = pp.load_model(pp.DEV).requires_grad_(False)
    student, kd = build_model(args.start, "B", pp.DEV, exact_norm=True)
    names = list(student.named_parameters())
    constants = {id(p) for n, p in names if n.endswith((".b", "log_z", "log_c"))}
    groups = [{"params": [p for _, p in names if id(p) not in constants], "lr": 2e-5},
              {"params": [p for _, p in names if id(p) in constants], "lr": 2e-4}]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    warmup = 32
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i+1)/warmup, 1.0))
    if args.optimizer:
        state = torch.load(args.optimizer,map_location=pp.DEV)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
    metrics = {"arm": args.sampler, "start": args.start, "optimizer_steps": args.steps, "start_step": args.start_step,
               "base_seed": args.base_seed, "batch_size": 8,
               "lr": 2e-5, "constant_lr": 2e-4, "warmup": warmup, "pool_refresh_every": 64,
               "paths_per_refresh": 64, "denoising_steps": args.passes, "last_steps": args.passes//2,
               "history": []}
    # Use distinct states sampled without replacement in each refresh interval.
    for refresh in range(args.steps//64):
        opt.zero_grad(set_to_none=True)
        pool = build_pool(student, args, refresh)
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
        done = 64 * (refresh + 1)
        if done % args.save_every == 0 or done == args.steps:
            checkpoint = args.out / f"step{args.start_step + done}.pt"
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(student.state_dict(), tmp)
            tmp.replace(checkpoint)
            if done == args.steps:
                tmp = args.out / "optimizer.tmp"
                torch.save({"opt":opt.state_dict(), "sched":sched.state_dict()},tmp)
                tmp.replace(args.out / "optimizer.pt")


if __name__ == "__main__":
    main()
