"""Compare the original MDLM, its student, and speculative AR on unconditional text."""
import argparse
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

import plain_probe as pp
from e5_circuit import build_model
from spec_alpha import GPT2, load_target


@torch.inference_mode()
def speculative(target, draft, count, length, seed, draft_size=4):
    """Verify each row independently. Right padding is excluded from all attention."""
    device = next(target.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    tokens = torch.full((count, length + draft_size + 2), pp.BOS, device=device)
    lengths = torch.ones(count, dtype=torch.long, device=device)
    passes = torch.zeros_like(lengths)
    while (lengths <= length).any():
        active = torch.where(lengths <= length)[0]
        n = lengths[active]
        width = int(n.max())
        batch = torch.arange(len(n), device=device)
        positions = torch.arange(width, device=device).expand(len(n), -1)
        mask = positions < n[:, None]
        prefix = tokens[active, :width]
        history = draft.transformer(prefix, attention_mask=mask, position_ids=positions,
                                    use_cache=True)
        hidden = history.last_hidden_state[batch, n - 1]
        proposed, probs = [], []
        draft_mask = mask
        for j in range(draft_size):
            q = draft.lm_head(hidden).float().softmax(-1)
            token = torch.multinomial(q, 1, generator=rng)
            proposed.append(token)
            probs.append(q)
            if j + 1 < draft_size:
                draft_mask = torch.cat((draft_mask, torch.ones_like(mask[:, :1])), dim=1)
                history = draft.transformer(token, past_key_values=history.past_key_values,
                                            attention_mask=draft_mask, position_ids=(n + j)[:, None],
                                            use_cache=True)
                hidden = history.last_hidden_state[:, 0]

        proposals = torch.cat(proposed, dim=1)
        extra_pos = torch.arange(draft_size, device=device)
        verify = target.transformer(torch.cat((prefix, proposals), dim=1),
                                    attention_mask=torch.cat((mask, torch.ones_like(proposals)), dim=1),
                                    position_ids=torch.cat((positions, n[:, None] + extra_pos), dim=1),
                                    use_cache=False).last_hidden_state
        # First proposal follows the last real prefix token. The bonus follows the last proposal.
        hidden = torch.cat((verify[batch, n - 1][:, None], verify[:, width:]), dim=1)
        p = target.lm_head(hidden).float().softmax(-1)
        q = torch.stack(probs, dim=1)
        proposal_idx = proposals.unsqueeze(-1)
        ratio = p[:, :-1].gather(-1, proposal_idx) / q.gather(-1, proposal_idx)
        accept = torch.rand(proposals.shape, device=device, generator=rng) < ratio.squeeze(-1)
        accepted = accept.long().cumprod(1).sum(1)
        idx = accepted.clamp(max=draft_size - 1)
        residual = (p[batch, idx] - q[batch, idx]).clamp_min(0)
        next_probs = torch.where((accepted == draft_size)[:, None], p[:, -1], residual)
        next_token = torch.multinomial(next_probs, 1, generator=rng).squeeze(1)
        tokens[active[:, None], n[:, None] + extra_pos] = proposals
        tokens[active, n + accepted] = next_token
        lengths[active] += accepted + 1
        passes[active] += 1
    return tokens[:, 1:length + 1], passes.tolist()


@torch.inference_mode()
def score(judge, xs):
    rows = []
    for x in xs.split(4):
        logits = judge(x, use_cache=False).logits[:, :-1].float()
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none")
        for row, loss in zip(x, nll):
            rows.append({"nll": float(loss.double().mean()), "entropy": pp.unigram_entropy(row[None])})
    return rows


@contextmanager
def half_teacher(student, teacher, attention_module, teacher_attention, steps, teacher_first):
    """Switch after half the reveal steps. The first model also picks position zero."""
    forward = pp.forward_logits
    student_attention = attention_module.regular_attention_multi_headed
    calls = 0

    def choose_model(_, x):
        nonlocal calls
        use_teacher = (calls <= steps // 2) == teacher_first
        calls += 1
        attention_module.regular_attention_multi_headed = teacher_attention if use_teacher else student_attention
        return forward(teacher if use_teacher else student, x)

    pp.forward_logits = choose_model
    try:
        yield
        assert calls == steps + 1
    finally:
        pp.forward_logits = forward
        attention_module.regular_attention_multi_headed = student_attention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["student", "teacher", "teacher_first", "teacher_last", "ar"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--student-checkpoint", default="ckpt/e1_bc256/stageB.pt")
    parser.add_argument("--steps", nargs="+", type=int, help="Denoising steps for a pure MDLM arm")
    args = parser.parse_args()
    device = pp.DEV
    pp.PIN0 = True
    length, batch_size = 256, 8
    seeds = [1100, 1200]
    hybrid = args.arm in ("teacher_first", "teacher_last")
    configs = [32] if hybrid else [4] if args.arm == "ar" else [16, 32, 128]
    if args.steps is not None:
        if hybrid or args.arm == "ar" or min(args.steps) < 1:
            parser.error("--steps requires a student or teacher arm and positive step counts")
        configs = args.steps
    if hybrid or args.arm == "teacher":
        teacher = pp.load_model(device)
    if hybrid:
        attention_module = sys.modules[type(pp.blocks(teacher)[0]).__module__]
        teacher_attention = attention_module.regular_attention_multi_headed
    student_path = args.student_checkpoint
    if hybrid or args.arm == "student":
        model, _ = build_model(student_path, "B", device, exact_norm=True)
        model_name = student_path
    elif args.arm == "teacher":
        model, model_name = teacher, pp.MDLM
    else:
        model = load_target()
        model_name = GPT2
        draft = AutoModelForCausalLM.from_pretrained("ckpt/drafts/gpt2_draft_4L").to(device).eval()
    judge = AutoModelForCausalLM.from_pretrained(pp.snapshot("openai-community/gpt2-large")).to(device).eval()
    result = {"arm": args.arm, "job": os.environ["JOB_ID"], "device": os.environ["CUDA_VISIBLE_DEVICES"],
              "model": model_name, "teacher": pp.MDLM if hybrid or args.arm == "teacher" else None,
              "draft": "ckpt/drafts/gpt2_draft_4L" if args.arm == "ar" else None,
              "length": length, "generated_tokens_per_sequence": length, "batch_size": batch_size,
              "temperature": 1.0, "top_p": 1.0, "scored_predictions_per_sequence": length - 1,
              "judge": "openai-community/gpt2-large", "configs": {}}
    for config in configs:
        rows = []
        for seed in seeds:
            for i in range(4):
                batch_seed = seed + i + (10000 if args.arm == "ar" else 0)
                if hybrid:
                    with half_teacher(model, teacher, attention_module, teacher_attention, config,
                                      teacher_first=args.arm == "teacher_first"):
                        xs = pp.sample(model, batch_size, length, config, batch_seed)
                    passes = [config + 1] * batch_size
                elif args.arm != "ar":
                    xs = pp.sample(model, batch_size, length, config, batch_seed)
                    passes = [config + 1] * batch_size  # one extra call to pin position zero
                else:
                    xs, passes = speculative(model, draft, batch_size, length, batch_seed, config)
                assert xs.shape == (batch_size, length) and (xs >= 0).all() and (xs < pp.MASK).all()
                for row, xs_row, n_pass in zip(score(judge, xs), xs.tolist(), passes):
                    rows.append(dict(row, tokens=xs_row, passes=n_pass, batch_seed=batch_seed))
            print(f"{args.arm} {config}: {len(rows)} samples", flush=True)
        result["configs"][config] = {"rows": rows, "ppl": math.exp(sum(r["nll"] for r in rows)/len(rows)),
                                     "entropy": sum(r["entropy"] for r in rows)/len(rows)}
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(args.out)
        print(args.arm, config, "PPL", result["configs"][config]["ppl"], flush=True)


if __name__ == "__main__":
    main()
