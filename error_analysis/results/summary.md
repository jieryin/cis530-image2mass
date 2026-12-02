# CIS530 test error analysis

Source commit: `31afc42`.

| System | Full correct | Hard correct |
|---|---:|---:|
| GPT Pointwise | 921/1000 | 120/168 |
| Qwen Pointwise ZS | 650/1000 | 73/168 |
| Pointwise LoRA | 895/1000 | 95/168 |

## GPT Pointwise error distribution

| Slice | Errors / slice | Slice error rate | Share of all errors |
|---|---:|---:|---:|
| Volume-rule correct, ratio < 1.5 | 10/49 | 20.4% | 12.7% |
| Volume-rule correct, ratio >= 1.5 | 21/783 | 2.7% | 26.6% |
| Volume-rule error, ratio < 1.5 | 21/34 | 61.8% | 26.6% |
| Volume-rule error, ratio >= 1.5 | 27/134 | 20.1% | 34.2% |

## Pointwise LoRA error distribution

| Slice | Errors / slice | Slice error rate | Share of all errors |
|---|---:|---:|---:|
| Volume-rule correct, ratio < 1.5 | 9/49 | 18.4% | 8.6% |
| Volume-rule correct, ratio >= 1.5 | 23/783 | 2.9% | 21.9% |
| Volume-rule error, ratio < 1.5 | 21/34 | 61.8% | 20.0% |
| Volume-rule error, ratio >= 1.5 | 52/134 | 38.8% | 49.5% |

## Matched outcomes and examples

Compared with Qwen Pointwise ZS: 302 corrected, 57 newly incorrect, 48 wrong in both, 593 correct in both.

- Corrected vs. Qwen Pointwise ZS, `test-00035`: gold A, B → A. Gold A/B 0.95/0.41 lb. LoRA A/B 1.135/0.507 lb.
- Newly incorrect vs. Qwen Pointwise ZS, `test-00108`: gold B, B → A. Gold A/B 0.13/0.25 lb. LoRA A/B 0.607/0.218 lb.
- Both wrong vs. Qwen Pointwise ZS, `test-00011`: gold A, B → B. Gold A/B 0.2/0.15 lb. LoRA A/B 0.289/0.472 lb.

Compared with GPT Pointwise: 32 corrected, 58 newly incorrect, 47 wrong in both, 863 correct in both.

- Corrected vs. GPT Pointwise, `test-00035`: gold A, B → A. Gold A/B 0.95/0.41 lb. LoRA A/B 1.135/0.507 lb.
- Newly incorrect vs. GPT Pointwise, `test-00108`: gold B, B → A. Gold A/B 0.13/0.25 lb. LoRA A/B 0.607/0.218 lb.
- Both wrong vs. GPT Pointwise, `test-00011`: gold A, B → B. Gold A/B 0.2/0.15 lb. LoRA A/B 0.289/0.472 lb.

## Example images

- test-00035: [A](images/test-00035-A.png) · [B](images/test-00035-B.png)
- test-00108: [A](images/test-00108-A.png) · [B](images/test-00108-B.png)
- test-00011: [A](images/test-00011-A.png) · [B](images/test-00011-B.png)
