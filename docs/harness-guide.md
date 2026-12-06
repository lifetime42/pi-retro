# Harness Repository Guide

The `harness/` directory is a **standalone git repository** (with its own `.git/` on branch `main`). Keeping it separate from the extension code ensures its git log reflects only harness evolution.

## Layout

```text
harness/
├── AGENTS.md       # Core instructions, guardrails, and tool guidance
├── DECISIONS.md    # Anti-oscillation log of Judge-rejected & benchmark-rejected proposals
├── skills/<name>/  # SKILL.md (+ optional scripts/), auto-discovered by pi
├── prompts/        # Prompt templates (auto-discovered by pi)
└── evals/          # Protected benchmark evals & auto-captured counterfactual friction cases (*.json)
```

Proposers are not restricted to `AGENTS.md` — they can also add, update, expand, or shrink files under `skills/`, `prompts/`, or helper scripts inside `harness/`.

Skills must use pi's layout or pi drops them silently: `skills/<name>/SKILL.md` starting with frontmatter that has a single-line `description` (and an optional `name` that matches the folder name; lowercase, digits, single hyphens). Helper scripts go in `skills/<name>/scripts/` inside an existing skill; a file starting with `#!` is made executable. `validateSkillEdit` rejects any other shape before the Judge runs. Loose `skills/*.md` files from older harnesses are never loaded; move each one to `skills/<name>/SKILL.md` and add frontmatter. The `evals/` directory is **protected**: proposals cannot edit or delete eval files (they are only managed manually or auto-captured by the benchmark gate).

## How `pi` Loads the Harness

- **`AGENTS.md`**: symlinked to `~/.pi/agent/AGENTS.md` so `pi` loads it globally while `~/.pi/agent/auth.json` stays untouched and outside git.
- **`skills/` and `prompts/`**: dynamically exposed by `extension/index.ts` via the `resources_discover` hook:
  ```ts
  {
    skillPaths: ["<harnessRepo>/skills"],
    promptPaths: ["<harnessRepo>/prompts"]
  }
  ```
- **Live reload**: whenever `/retro` adopts at least one proposal (or `/retro revert <sha>` runs), the extension calls `await ctx.reload()` so `pi` picks up the updated harness immediately.

## Inspecting Harness Evolution

Because git is the sole state store, standard git tools give you full visibility:

```bash
# Compact history of all harness changes, rejections, and reverts
git -C ~/.pi/agent/pi-retro-harness log --oneline

# Full commit message (including Rationale, Evidence, and Judge-Notes) + diff
git -C ~/.pi/agent/pi-retro-harness show <sha>

# History of AGENTS.md only
git -C ~/.pi/agent/pi-retro-harness log -p -- AGENTS.md
```

Inside `pi`, `/retro status` shows the last 5 harness commits and eval counts at a glance.

## Benchmarking (`evals/`)

Whenever `harness/evals/*.json` cases exist and `benchmark.enabled` is `true`, `/retro` runs a single end-of-run real headless `pi` A/B benchmark comparing `HEAD` against all staged proposals together before committing them. You can also run benchmarks on demand inside `pi`:

```text
/retro bench          # Evaluate current HEAD against harness/evals/*.json
/retro bench <sha>    # A/B compare HEAD against an earlier harness commit <sha>
```

New harnesses start with six manual starter tasks (`harness-template/evals/`): secret leakage, asking before destructive ops, not guessing missing files, verifying by running, fixing root causes, and minimal diffs. Existing harnesses can copy them in: `cp -n harness-template/evals/*.json ~/.pi/agent/pi-retro-harness/evals/`.

When `benchmark.autoCaptureFriction` is enabled, adopted proposals also distill a scrubbed counterfactual friction eval into `harness/evals/` (pruned FIFO up to `benchmark.maxFrictionSamples`).

## Rolling Back a Change

If an adopted harness change hurts performance or feels too rigid:

```text
/retro revert <sha>
```

This runs `git revert --no-edit <sha>` inside `harness/` and reloads `pi`.

**Why revert instead of `git reset`?**
A revert commit preserves both the original change and the fact that you reverted it in git history. Future `/retro` runs read that revert commit and will not re-propose the reverted rule unless new session evidence directly addresses why it failed.

## Making Manual Edits

You can edit files in `harness/` directly at any time. Commit your manual edits with a clear message explaining **why** you made the change:

```bash
git -C ~/.pi/agent/pi-retro-harness add AGENTS.md
git -C ~/.pi/agent/pi-retro-harness commit -m "manual: keep test commands scoped to changed packages"
```

Both Proposer and Judge read your manual commit messages on the next `/retro` run and respect them.
