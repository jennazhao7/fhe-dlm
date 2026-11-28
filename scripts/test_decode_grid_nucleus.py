"""Small CPU tests for truncated speculative sampling. Run from the repository root."""
import torch
from transformers import GPT2Config, GPT2LMHeadModel

import decode_grid as grid


def toy_model():
    config = GPT2Config(vocab_size=5, n_positions=40, n_embd=16, n_layer=1,
                        n_head=2, attn_pdrop=0, resid_pdrop=0, embd_pdrop=0,
                        bos_token_id=0, eos_token_id=0)
    model = GPT2LMHeadModel(config).eval()
    model.lm_head = torch.nn.Linear(16, 5)
    return model


@torch.no_grad()
def exact_marginals(model, threshold):
    prefix = torch.zeros(1, 1, dtype=torch.long)
    mass = torch.ones(1)
    for _ in range(3):
        probability = grid.truncated(model(prefix, use_cache=False).logits[:, -1], threshold)
        mass = (mass[:, None] * probability).flatten()
        next_token = torch.arange(5).repeat(len(prefix))[:, None]
        prefix = torch.cat([prefix.repeat_interleave(5, 0), next_token], 1)
    return (mass[:, None, None] * torch.nn.functional.one_hot(prefix[:, 1:], 5)).sum(0)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(28)
    grid.pp.BOS = 0
    grid.pp.DEV = 'cpu'
    target, draft = toy_model(), toy_model()
    with torch.no_grad():
        draft.lm_head.bias.add_(torch.tensor([-1.2, -.9, .5, .9, 1.3]))
    for threshold in (1., .95, .9):
        accepted = []
        _, calls = grid.spec_ar(target, target, 32, 12, torch.Generator().manual_seed(5432),
                                threshold, 3, accepted)
        assert len(accepted) == 96 and set(accepted) == {3} and set(calls) == {3}
        draws = [grid.spec_ar(target, draft, 128, 3, torch.Generator().manual_seed(5700+i),
                              threshold, 2)[0] for i in range(24)]
        empirical = torch.nn.functional.one_hot(torch.cat(draws), 5).float().mean(0)
        error = (empirical - exact_marginals(target, threshold)).abs().max().item()
        assert error < .04
        print(f'top_p={threshold:g}, full acceptance in {len(accepted)} blocks, max error={error:.4f}')


if __name__ == '__main__':
    main()
