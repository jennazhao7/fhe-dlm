"""Check one 256-token squared-attention layer using four 64-token slot arrays."""
import argparse
import json
from types import SimpleNamespace

import numpy as np

from e5_circuit import Circuit, D, DM, HD, NH, NumpyBE


class BlockPair(Circuit):
    """Use the absolute positions of the key block for its rotary embedding."""

    def __init__(self, backend, query_positions, key_positions, config):
        super().__init__(backend, query_positions, config)
        self.key_circuit = Circuit(backend, key_positions, config)

    def rotary(self, dst, src, scale):
        if src == "k":
            self.key_circuit.rotary(dst, src, scale)
        else:
            super().rotary(dst, src, scale)


def check(seed):
    tokens, block_size = 256, 64
    rng = np.random.default_rng(seed)
    q, k, v = rng.standard_normal((3, tokens, NH, HD))
    mask = rng.integers(2, size=tokens)
    layer = {"ab": rng.normal(size=NH), "az": rng.uniform(100, 400, (NH, 2))}
    phase = np.outer(np.arange(tokens), 10000.0 ** (-np.arange(0, HD, 2) / HD))
    rotation = np.exp(1j * phase[:, None, :])

    def rotate(x):
        first, second = np.split(x, 2, axis=-1)
        z = (first + 1j * second) * rotation
        return np.concatenate([z.real, z.imag], axis=-1)

    scores = np.einsum("thd,uhd->htu", rotate(q), rotate(k)) / np.sqrt(HD)
    weights = (scores + layer["ab"][:, None, None]) ** 2 / layer["az"][:, mask, None]
    reference = np.einsum("htu,uhd->thd", weights, v).reshape(tokens, DM)

    blocks = [slice(i, i + block_size) for i in range(0, tokens, block_size)]
    positions = [{"cos": np.cos(phase[b]), "sin": np.sin(phase[b])} for b in blocks]
    cfg = SimpleNamespace(S=1.0, zfold=True, rotsum="log")
    backend = NumpyBE(block_size * D)
    actual = np.zeros_like(reference)
    block_only = np.zeros_like(reference)
    for i, queries in enumerate(blocks):
        for j, keys in enumerate(blocks):
            circuit = BlockPair(backend, positions[i], positions[j], cfg)
            for name, values in (("q", q[queries]), ("k", k[keys]), ("v", v[keys])):
                backend.enc(name, circuit.pack(values.reshape(block_size, DM)))
            circuit.attention_server(layer, mask[queries])
            if i == j:
                block_only[queries] = circuit.unpack(backend.dec("o"))
            if j == 0:
                backend.mov("total", "o")
            else:
                backend.add("total", "total", "o")
        actual[queries] = circuit.unpack(backend.dec("total"))
    np.testing.assert_allclose(actual, reference, atol=1e-10, rtol=1e-10)
    if np.allclose(block_only, reference):
        raise ValueError("The input did not distinguish local and global attention")
    return {"seed": seed, "tokens": tokens, "tokens_per_block": block_size,
            "max_abs_error": float(np.max(np.abs(actual - reference))),
            "within_block_only_max_abs_error": float(np.max(np.abs(block_only - reference)))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=11)
    print(json.dumps(check(parser.parse_args().seed), indent=2))
