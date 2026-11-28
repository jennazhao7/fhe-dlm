# Projected server cost per committed token

Projected from the cost model, not measured. The calculation uses the observed model-call counts for 256 tokens. It applies the E0 operation counts, one-GPU matvec timings and four-GPU bootstrap timings. The E0 packed path covers single-ciphertext AR queries. A 256-token DLM query uses its multi-ciphertext path. Each DLM call covers the whole 256-token context. Each AR verify call covers the draft and the bonus position, with a growing context. The estimate omits draft computation, client work, network transfer, process restart and key setup. The AR context grows linearly with the observed mean number of verifier calls. E0 assumes fixed normalization, degree-31 GELU and squared attention. The measured quality belongs to the actual plaintext models and cannot establish the quality of this surrogate AR circuit.

| Setting | Mean calls | Projected server min/token |
|---|---:|---:|
| DLM, 17 calls | 17.0 | 4.25 |
| DLM, 33 calls | 33.0 | 8.24 |
| DLM, 65 calls | 65.0 | 16.23 |
| DLM, 129 calls | 129.0 | 32.21 |
| DLM, 256 calls | 256.0 | 63.92 |
| Speculative AR, draft 2 | 162.6 | 2.33 |
| Speculative AR, draft 4 | 153.2 | 2.35 |
| Speculative AR, draft 8 | 150.0 | 2.57 |
| Speculative AR, draft 16 | 150.2 | 3.25 |

For a DLM budget of P calls, server min/token = P × pass_cost(256, 256).server_s / (60 × 256). For a draft of d and N mean verifier calls, set J = round(N). Sum pass_cost(d + 1, min(256, floor(256 i/J) + d + 1)).server_s for i from 0 to J − 1. Multiply the sum by N/J and divide by 60 × 256. Both formulas use scripts/e0_cost_model.py with FHEDLM_GPU=1 and FHEDLM_PACKED=1.
