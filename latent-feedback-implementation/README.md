# Latent-feedback implementation notes and original toy sample

*Original implementation notes and code for the Intelligence Archive, 2026-12-20. No upstream source file is vendored. See `PROVENANCE.md` for source pins, licenses, and the test record.*

## Linked implementations

| Implementation | What it provides | Important qualification |
|---|---|---|
| [xjxyys/ALF](https://github.com/xjxyys/ALF), commit [`384a7968b7cf7602af23a33ac26f344e81cde0b6`](https://github.com/xjxyys/ALF/tree/384a7968b7cf7602af23a33ac26f344e81cde0b6) | JAX training and evaluation code for Attention Latent Feedback on mixture-of-experts transformers; **MIT** | This is the ALF authors' repository, not a drop-in implementation of every latent-feedback variant. Its README and third-party notices remain upstream. |
| [lucidrains/x-transformers](https://github.com/lucidrains/x-transformers), commit [`a6a46c6e02646129716da7da2542242ae0d969ca`](https://github.com/lucidrains/x-transformers/tree/a6a46c6e02646129716da7da2542242ae0d969ca) | Third-party transformer implementation containing [`x_transformers/full_bandwidth.py`](https://github.com/lucidrains/x-transformers/blob/a6a46c6e02646129716da7da2542242ae0d969ca/x_transformers/full_bandwidth.py); **MIT** | This is a third-party implementation, not represented here as the full-bandwidth paper authors' official release. No code from it is copied into this PR. |

## Original NumPy reference

`latent_feedback.py` implements the full-bandwidth paper's gated fusion equation directly:

```text
fused = W^H previous_hidden ⊙ sigmoid(W^G token_embedding)
```

The function uses row vectors, so `previous_hidden @ value_weight.T` is the row-vector equivalent of the paper's `W^H @ previous_hidden` notation. `ToyLatentFeedbackRecurrence` then applies a small `tanh` projection as a stand-in block and carries the resulting state to the next step.

This is intentionally a **toy recurrence**, not a complete language model:

- it has no tokenizer, transformer blocks, language-modeling loss, or training loop;
- it does not implement the papers' multi-pass training schedules or ALF read paths;
- it does not provide a KV cache, checkpoint loading, or speculative decoding;
- because the value pathway multiplies the previous state, a purely zero initial state stays zero in this minimal block. The demo supplies a nonzero initial state.

## Run and test

From this directory:

```bash
python -m pip install -r requirements.txt
python latent_feedback.py
python test_latent_feedback.py
```

The test command was run with Python 3.13.17 and NumPy 2.5.5: **4 tests passed**. The tests check the manual fusion equation, the zero-value-path case, recurrence/state hand-off, and shape validation. They do not certify a pretrained model or reproduce any paper benchmark.
