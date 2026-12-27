---
name: intelligence-archive
description: Research, browse, and contribute to the Intelligence Archive — an open library of original ML/AI research notes. Use when a task needs archive topics, technique entries, source pins, license or provenance checks, or guidance on adding a new note under the archive's attribution and evidence rules.
---

# Intelligence Archive skill

This repository is an open library of original ML/AI research notes. Each top-level folder is a self-contained topic with a `README.md` (scope, boundaries, synthesis) and a `PROVENANCE.md` (exact source pins, licenses, searches, and verification limits). Some topics also carry `NOTICE.md`, `THIRD_PARTY_NOTICES.md`, runnable examples, or benchmark records.

Start with [INDEX.md](INDEX.md) for the tree view and one-line blurbs, or [README.md](README.md) for purpose, license, and contribution overview.

## When to use this skill

Use it to:

- find which archive topic covers a method, paper, or system;
- read a topic's synthesis without re-deriving the literature map;
- check a claim's evidence status and provenance before citing or reusing it;
- look up a technique entry in the `pretrain-index/` mirror;
- add a new topic, note, or correction that fits the archive's rules.

Do not use this archive as a source of vendored upstream code, weights, datasets, prompts, figures, logs, checkpoints, or benchmark tasks. It is an attribution-and-synthesis archive.

## First-read workflow

1. **Locate the topic.** Open [INDEX.md](INDEX.md) or list top-level directories. Topic folder names are kebab-case and usually match the method or subject (`diloco-family`, `sparse-attention`, `mech-interp-sae`, `pretraining-checkpoint-merging`). For cross-topic tracing by method name, alias, or technique id, start with [CONCEPTS.md](CONCEPTS.md): it groups topics by theme, maps README cross-references, lists multi-home concepts, and renders the pretrain-index edge graph.
2. **Read the topic `README.md` in full or its opening sections.** Check the scope boundaries: sibling folders deliberately split related work (for example, EBFT versus classic EBMs, data mixing versus data sanitization, pretraining-trajectory merging versus cross-run merging, SWA foundations versus SWA systems).
3. **Read `PROVENANCE.md` before relying on a number, pin, license, or reproduction claim.** It records exact commit hashes, arXiv versions, license distinctions, what was searched, and what was not verified.
4. **Check the evidence label.** Notes use explicit conventions such as "author-reported", "abstract only", "not independently reproduced", or "source-verified". Do not promote such claims to independently confirmed results.
5. **Follow cross-links.** Topic READMEs link sibling notes; the archive is intentionally organized as a linked graph, not isolated files.

### Nested indexes

- `language-model-training/` is an umbrella for benchmark subfolders (`nanogpt-slowrun/`, `nanogpt-speedrun/`, `noise-no-backprop/`) with shared notices. It does not imply identical benchmark rules.
- `pretrain-index/` mirrors 284 curated technique entries grouped into eight pillars (`architecture/`, `data/`, `evaluation/`, `multimodal/`, `optimization/`, `precision/`, `scaling/`, `systems/`), each with category subfolders and per-pillar `README.md`, `PROVENANCE.md`, and `NOTICE.md`. Excluded entries are listed there with reasons; do not assume the mirror is exhaustive. Sixteen entries were re-included after a minimal local correction; each correction is recorded under `## Local corrections` in the pillar `PROVENANCE.md`, which is the place to check before relying on a corrected entry's pseudocode or evidence tier.
- Some topics ship `examples/` with original small scripts; treat them as illustrative, not as upstream reproductions.

## Searching the archive

Run searches from the repository root. Prefer targeted text search before opening large files.

```text
# find topics mentioning a method or keyword
rg -l "query rewriting" --glob "*/README.md"

# find technique entries by title or frontmatter name
rg -l "^name:.*(YaRN|softcap)" pretrain-index

# list all technique entries in a pillar or category
ls pretrain-index/architecture/attention-mechanisms

# find explicit evidence caveats
rg -n "not independently reproduced|author-reported|abstract only" <topic>

# find source pins and licenses
rg -n "commit|arXiv|license|CC BY|MIT|Apache" <topic>/PROVENANCE.md
```

Tips:

- For cross-topic lookup by method name or alias, search `CONCEPTS.md` first; its multi-home concept section links a technique file to every topic folder that mentions it, and its edge graph shows `requires`, `synergizes_with`, `conflicts_with`, and `evolved_from` relations.
- Read a topic `README.md` first, then use `rg` inside that folder to jump to specific sections.
- In `pretrain-index/`, entries are Markdown files with YAML frontmatter (`id`, `name`, `category`) and related-technique edges. Frontmatter edges may point to excluded or unmirrored entries; confirm the target file exists before following it.
- Prefer relative links inside the archive. Absolute GitHub links in older notes may still work but relative paths are canonical.
- If searching by concept, try the method name, common abbreviations, and the paper title; notes often list all three.

## Evidence, attribution, and reuse rules

- **Original notes.** Archive prose is written for this repository, usually as a synthesis or secondary note. Where third-party sources are referenced, they are cited and pinned, not relicensed.
- **Preserve distinctions.** Keep license differences, exact commit pins, paper versions, and author-reported versus reproduced status intact when quoting or summarizing.
- **Do not vendor upstream artifacts.** That includes source code, prompts, datasets, weights, checkpoints, figures, logs, benchmark/canary tasks, and binaries. Inline pseudocode in `pretrain-index/` entries is source-mirrored text that was syntax-checked, not executed, except where a local correction is recorded in the pillar `PROVENANCE.md` and the corrected block was run. Model or binary artifacts are disallowed by the structural checks.
- **No credential material.** Never add tokens, cookies, passwords, private keys, or personal data.
- **License.** New archive content is provided under MITNC-1.0 (MIT plus a no-Anthropic restriction; see [LICENSE](LICENSE)). No third-party material is relicensed. When contributing, state the origin of any referenced material and why you have the right to contribute it.
- **Validators are structural only.** Passing link, provenance, mirror, syntax, or curation checks does not certify factual accuracy or third-party rights.

## Contributing a topic or change

1. Work on a branch or dedicated worktree created from the current `main`; do not commit directly to `main`.
2. Match the existing topic layout:
   - `<topic>/README.md` — scope, method map, evidence labels, cross-links;
   - `<topic>/PROVENANCE.md` — exact source pins, licenses, searches, verification limits, and the required contribution-rights section;
   - optional `NOTICE.md` / `THIRD_PARTY_NOTICES.md` when third-party terms need to be recorded;
   - optional original examples under `<topic>/examples/` (small, syntax-checked, no upstream copies).
3. Keep new topic prose original. Quote sparingly and attribute precisely. Mark every empirical claim as author-reported unless this archive independently reproduced it.
4. For `pretrain-index/` changes, do not hand-edit mirrored entries or add unmirrored ones. Mirror updates are governed by the source commit, manifest, and exclusion records, and must be revalidated against the source. The one exception is a re-included entry whose exclusion defect was corrected locally: record the correction under `## Local corrections` in the pillar `PROVENANCE.md` and keep the source pin unchanged.
5. Scan staged files for secrets and credentials, then inspect the staged diff:

```text
git add <files>
git diff --cached --check
git diff --cached
```

6. If the structural validators are available in your environment, run them against the repository root. In the maintainer checkout they sit beside the repository checkout, so from the worktree root:

```text
python -B ../validate_deep_research.py .
python -B ../validate_mirror.py .
python -B ../audit_mirror_syntax.py .
python -B ../validate_curation.py .
```

Expected healthy output includes zero broken local links, zero local/draft hygiene hits, zero missing rights declarations, zero Python syntax errors, zero CSV errors, zero model/binary artifacts, zero mirror syntax errors, and zero curation errors.

7. Commit with a focused message and open a pull request against `main` describing what changed and which sources or pins were used.

### Syncing and cleaning up checkouts

Run the routine in this order before creating a worktree, and again after a pull request merges:

```text
git restore .
git fetch --prune origin
git merge --ff-only origin/main
```

`git restore .` comes first because a fast-forward merge aborts while the working tree has uncommitted edits. Archive notes are content-only, so uncommitted edits in a maintainer checkout are scratch work and should be discarded rather than merged. Then create the worktree from the updated commit:

```text
git worktree add ../<topic> -b research/<topic> origin/main
```

After the pull request is merged, remove the worktree and delete its merged branch:

```text
git worktree remove --force ../<topic>
git branch -D research/<topic>
git worktree prune
```

If `main` is already checked out in another worktree, `git checkout main` fails there; sync that checkout with `git restore .` and the ff-only merge instead of switching branches. Check `git merge-base --is-ancestor <branch> origin/main` before deleting a branch, and leave any unmerged branch in place.

## Quick reference

| Path | Purpose |
|---|---|
| `INDEX.md` | Tree view of all top-level topics with blurbs |
| `CONCEPTS.md` | Cross-topic concept graph, multi-home concepts, and pretrain-index edge map |
| `README.md` | Purpose, license overview, status list |
| `LICENSE` | MITNC-1.0 text |
| `<topic>/README.md` | Topic scope and synthesis |
| `<topic>/PROVENANCE.md` | Pins, licenses, verification limits |
| `pretrain-index/README.md` | Pillar counts and exclusion totals |
| `language-model-training/THIRD_PARTY_NOTICES.md` | Shared notices for benchmark subfolders |
