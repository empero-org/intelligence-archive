# pretrain-index architecture pillar mirror

This directory mirrors a curated subset of technique Markdown entries from [Sudhendra/pretrain-index](https://github.com/Sudhendra/pretrain-index) at commit `43d662b513b47cb68180d7b075171f3bba807f06`.

## Scope

| Category | Assigned | Mirrored | Excluded |
|---|---:|---:|---:|
| `attention-mechanisms` | 19 | 14 | 5 |
| `positional-encoding` | 10 | 7 | 3 |
| `ffn-activations` | 6 | 4 | 2 |
| `moe-routing` | 13 | 8 | 5 |
| `subquadratic-hybrids` | 13 | 8 | 5 |
| `residual-normalization` | 14 | 6 | 8 |
| `memory-and-scaling` | 11 | 5 | 6 |
| `initialization-parametrization` | 5 | 2 | 3 |
| **Total** | **91** | **54** | **37** |

**37 confirmed defective or rights-review entries are excluded.** Eight entries were re-included after local correction; see [PROVENANCE.md](PROVENANCE.md) for the reasons, the local corrections, and the complete inventory.

Filenames and category paths are preserved for included entries under `pretrain-index/architecture/<category>/<filename>`. Frontmatter edges are preserved as source metadata and may reference excluded or unmirrored techniques. Only the remaining technique Markdown and its inline/code-fence pseudocode are included. External papers, figures, datasets, weights, checkpoints, and external repository artifacts are not vendored.

## Licensing and provenance

The source repository dedicates its original content and code to **CC0 1.0 Universal** and describes clean-room original synthesis with independent minimal pseudocode. This is a rights basis, not an independent technical or license certification. See [PROVENANCE.md](PROVENANCE.md) for the file inventory, exclusions, and review limits, and [NOTICE.md](NOTICE.md) for the CC0 notice and archive MITNC-1.0 notice/flow-down. Cited external works retain their own licenses.

## Validation

- Mirror integrity: **54/54** included files match after CRLF/LF normalization, with the eight local corrections recorded in PROVENANCE; **0 content discrepancies**.
- Frontmatter: **54/54** included entries parsed with the required fields and matching IDs.
- Fenced Python: **54** included blocks passed syntax compilation; the snippets were not executed, except the locally corrected blocks, which were run on CPU.
- The general archive validator is run by the maintainer; final combined results are recorded in the PR description. External citation targets and technical claims were not comprehensively network-validated.
