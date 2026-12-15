# CLAUDE.md

Context for future Claude sessions working on this toolkit. Read this
before making changes.

## What this is

A bash + Python toolkit (`run_assignments.sh` + `yaml_helper.py`) that
executes a project's `build.sh`/`run.sh` using arguments, stdin lines and
environment variables described in an `assignment_config.yaml` file. It has two modes,
auto-detected by cwd:

- **Single-project mode**: cwd contains `.git` → run build/run directly.
- **Parent/collection mode**: cwd does NOT contain `.git` → treat
  immediate subfolders as git projects, recurse (re-invoke this same
  script) into each one, and aggregate results.

See `README.md` for user-facing usage; this file is about the
implementation.

## Architecture

- **`run_assignments.sh`** — all orchestration logic: mode detection,
  logging, the git update check, stage execution, stdin plumbing, status aggregation.
  The only file a user runs directly.
- **`yaml_helper.py`** — a stateless CLI. It's the *only* place YAML is
  parsed, and it never writes anything. Usage:
  `yaml_helper.py <config> select-module [--module NAME]`,
  `yaml_helper.py <config> folder [--module NAME]`, or
  `yaml_helper.py <config> <build|run> [--module NAME] [--count | --index N | --stdin-index N | --env-index N]`.
  Exit codes are load-bearing (see below).
- **`pyproject.toml`** — declares the `pyyaml` dependency so `uv run`
  can execute `yaml_helper.py` in an isolated env. `run_assignments.sh`
  prefers `uv run --project "$SCRIPT_DIR" python3 ...` when `uv` is on PATH,
  and falls back to bare `python3` (assumes PyYAML preinstalled) otherwise.
  Don't remove the fallback; some environments won't have `uv`.
- **`tests/run_tests.sh`** — end-to-end suite. See "Testing" below.
- **`examples/`** — three example projects (`greeter/` for stdin, `build-matrix/`
  for multi-config builds, `multi-module/` for module selection with `-m`). They have no `.git` (nested repos can't be
  committed); the tests copy them and `git init` the copies.

## Configuration model

### Modules (outermost layer)

A file is either:
- **modules**: a `modules` key holding one module object or a list of them.
  Each has a unique, non-empty `name`, an optional `folder` (defaults to
  `name`), and optional `build`/`run`. Top-level `folder`/`build`/`run` are
  rejected alongside `modules`.
- **single configuration**: no `modules` key. `folder`, `build` and `run` sit at
  the top level, and `folder` defaults to `.`.

Module choice (`resolve()` in `yaml_helper.py`):
- `--module NAME` picks the module named NAME. An unknown name is an error.
- No `--module`: the module named `current` is used. If there is none, it is an
  error that lists the available modules. The project folder name is **never**
  used to pick a module. (An earlier version did that; it was changed on purpose,
  so don't reintroduce it.)
- `--module` on a file without `modules` is an error.

`run_assignments.sh` parses `-m`/`--module`/`--module=NAME` and keeps the choice
in the global `MODULE_ARGS` array, which is `(--module NAME)` or empty. The
array is passed to every helper query. In single-project mode the runner calls
`select-module` before any git work, so a bad choice pulls and runs nothing.
In collection mode it forwards `--module` to each child run.

### Build/run forms (inside a module, or at the top level)

`build`/`run` can each be:
1. a single dict → **one** configuration. Its reserved keys `stdin`, `args` and
   `env` are not flags; every other key is a flag.
2. a single flat list of scalars → **one** configuration, positional args.
   Cannot carry stdin.
3. a list where every item is itself a dict or list → **N independent
   configurations**, run one after another, each reported separately. A
   failure in one never stops the rest.

Per configuration, `yaml_helper.py`'s `parse_config()` returns
`(argv_tokens, stdin_lines, env_spec)`:
- flags first (`-k v` / `--key v`), then the `args` list, so
  `{mode: quick, args: [x]}` → `--mode quick x`;
- `stdin` is a string (one line) or a list (one line per value);
  `_plain_values()` rejects mappings and nested lists;
- booleans render as lowercase `true`/`false` (`_to_text`). This was
  `True`/`False` before, which contradicted the documented behavior.

`normalize_configs()` collapses forms 1/2/3 into a list of raw configs.
Disambiguating (2) from (3) (both YAML lists) is by "every item is dict/list"
(→ form 3) vs "no item is" (→ form 2). A mix raises `ValueError`. Don't make
this smarter by guessing: wrap the values in their own list, as the examples do.

## Contract between the two files (don't break this silently)

`yaml_helper.py <config> select-module [--module NAME]` → exit 0, the chosen
module name on stdout (empty for a single configuration). Exit 2 if no module
can be chosen.

`yaml_helper.py <config> folder [--module NAME]` → exit 0, folder path (or `.`)
on stdout. The folder is the `folder` key, else the module name, else `.`.

`yaml_helper.py <config> <build|run> [--module NAME] --count` → number of
configurations (0 if present but empty, e.g. `build: []`).

`yaml_helper.py <config> <build|run> --index N` (0-based) → that config's
argv tokens, each followed by `\0` (empty output if none).

`yaml_helper.py <config> <build|run> --stdin-index N` (0-based) → that
config's stdin lines, each followed by `\0` (empty output if none).

`yaml_helper.py <config> <build|run> --env-index N` (0-based) → that config's
*merged* environment as `\0`-terminated fields in triples: `MODE`, `NAME`, `VALUE`
(`MODE` is `required`, `default` or `override`; `VALUE` is empty for `required`).
Empty output if there is none.

Every configuration is parsed and validated before any query is answered,
so `--count` also fails on a malformed config. Bash never sees a half-valid
section.

Exit codes, consumed by `run_all_configs_for_stage()` and `run_single_project()`
in `run_assignments.sh`:
- `0` — success.
- `3` — the `build`/`run` section doesn't exist. NOT an error: that stage is
  skipped with an info line. Distinct from present-but-empty (`[]`), which is
  exit `0` with `--count` printing `0`.
- `2` — real parse/read error (bad YAML, missing PyYAML, unreadable file,
  invalid mixed-list shape, invalid `args`/`stdin` shape, invalid modules
  (missing or duplicate names, mixed with top-level keys), a malformed `env` block at
  any level, no module that can be
  chosen, `--module` on a file without `modules`, or an out-of-range `--index` /
  `--stdin-index`).
- `1` — bad CLI usage (including an unknown option or `-m` with no value). In
  the runner, a module that cannot be chosen also ends the single-project run
  with status 1, after the error is logged and the status file is written.

If you change these semantics, update the `rc` handling in
`run_all_configs_for_stage()`. There is exactly one such block, shared by
both stages.

### Why per-config `--index` / `--stdin-index` (not one big dump)

Bash strings can't contain NUL bytes. Packing N configs' NUL-joined args into
one blob and splitting it in bash can't work, because the NUL that separates
configs is the same byte used inside a config. So the runner asks for one
config at a time and reads each reply straight from a temp file with
`readarray -d ''`. Stdin is handled the same way: `--stdin-index` output is
written to a temp file, never held in a bash variable, so blank lines and
embedded newlines survive. Don't "optimize" these into a single call.

## How stdin reaches the script

In `run_stage()`, the `stdin_file` argument (6th positional) is either empty
or a file with one line per stdin value.
- Non-empty file: the script runs with `< $stdin_file`, the lines are logged
  as `⏎ <line>` under an info line, and the count is shown.
- Empty or absent: the script runs with `< /dev/null`. A script that prompts
  without a configured answer gets EOF instead of blocking the run. This is
  deliberate: the old behavior inherited the terminal's stdin, which could hang
  a scheduled or unattended run. Don't remove it.

`run_all_configs_for_stage()` builds the file with `printf '%s\n' "${items[@]}"`,
guarded by a length check. An unguarded `printf '%s\n'` with zero arguments
prints one newline, which would silently give every script one blank line of
input.

## Environment variables

Shape: `env: {required: [NAMES], default: {NAME: v}, override: {NAME: v}}`, at
three levels: top of the file (beside `modules`, or the single-config keys), inside
a module, and inside one dict configuration.

- **Parsing and merging live only in `yaml_helper.py`.** `parse_env()` validates one
  block into `{NAME: (mode, text)}`; `shared_env()` merges top-level then module;
  the `--env-index` branch of `main()` merges the configuration's own entries on
  top. The most specific level wins **per name, replacing the entry whole, mode
  included**. That is what lets a configuration waive a shared `required` with a
  `default`. Don't turn it into a per-mode merge.
- **Validation is strict on purpose.** Unknown keys inside `env` (typo `defaults`),
  invalid names, one name twice in a block, list/mapping values and NUL in values are
  all exit 2. Shared env is validated in the `build`/`run` path **before** the
  section's configurations, so a bad top-level/module block fails `--count` for both
  stages. `select-module` and `folder` do not validate env.
- **Applied in `run_stage()`** (the 7th positional is the env file, read with
  `readarray -d ''`; empty elements survive). The script is started as
  `env NAME=VALUE ... bash ./script`, inside the existing subshell. Never `export`
  in the runner: that would leak an override into the next configuration and into
  the runner's later steps. "Temporary" is the point.
- **`required` and `default` are judged with `printenv`, never `${!name}`.** The
  runner has its own unexported shell variables (`MODULE`, `RED`, `STATUS_FILE`, ...);
  an indirect expansion would see them and wrongly report a variable as provided.
  `test_env_required_is_judged_on_the_environment_not_shell_variables` is the only
  guard.
- **Empty handling is deliberately asymmetric.** `required`: unset **or empty** fails
  (an exported-but-blank key is almost always a mistake). `default`: only **unset**
  triggers it (the user said "if they don't exist", and an exported empty value is a
  deliberate choice). Documented in the README; if you change either, change both
  the README note and the tests.
- **A missing required variable returns 2 from `run_stage()` without executing.** It
  is counted in `STAGE_TOTAL` but not `STAGE_PASSED`, and the loop continues,
  exactly like any other failed configuration. One error line, naming all missing
  variables at once. The name list is not upper-cased (the BOLD+UPPERCASE rule is
  for captured script output; upper-casing would corrupt names like `http_proxy`).
- **Names only in the log, never values.** Values are frequently secrets, unlike
  stdin answers. Don't add value echoing, including in debug output.
- `env` is a reserved dict key next to `stdin` and `args`. A flat list can't carry it.

## Git update check

`do_git_reset_pull()` no longer resets unconditionally. `check_git_state()` does
`git fetch`, then compares `HEAD` with the branch's upstream (`@{u}`), and sets
`GIT_STATE`:

- `current` — `HEAD` already contains the upstream tip (`git merge-base
  --is-ancestor <upstream> HEAD`): equal to it, or **ahead** of it. Nothing is reset
  or pulled.
- `stale` — the upstream has commits `HEAD` lacks (behind or diverged). Then
  `git reset --hard`, then `git pull` on `main`/`master` only (unchanged rule).
- `unknown` — no upstream (local-only repo, detached HEAD), the fetch failed, the
  upstream ref is missing after fetching, or the comparison errored. Warning;
  nothing is reset or pulled.

Why, and the decisions that are easy to get wrong:

- **The point is to keep generated files across re-runs.** `git reset --hard`
  reverts tracked files, which is where a build's output lands if it is tracked. It
  never touches untracked or ignored files. So the reset is only worth its cost when
  something newer exists to move to.
- **Reset only on a *positively detected* mismatch.** `unknown` must not fall through
  to a reset. That used to be the behavior (reset, then a failing pull that only
  warned), and it is exactly what wipes artifacts on a machine that is offline or a
  repo with no remote.
- **"Latest" means "has the upstream tip", not "equals it".** `is-ancestor`, not an
  equality check, so a checkout with unpushed local commits is `current`. Equality
  would reset an ahead-only checkout on every run, for no benefit (there is nothing
  to pull). The tests pin this.
- **`git fetch` is the probe, never `git pull`.** Fetch updates remote-tracking refs
  only and cannot touch the working tree. Don't swap in `git pull --dry-run` or a
  `git status` that needs the tree; and don't drop the fetch, or the comparison runs
  against whatever the last fetch left (the tests catch this).
- Only the existing `main`/`master` rule gates the pull. A non-main branch that is
  behind its upstream is still reset (as before) but never pulled, so it stays behind
  and is reset on every run. That is a known consequence of leaving the pull rule
  alone, called out in the README's notes.
- `.git` must be a directory (`[ -d .git ]`), as everywhere else in the runner.

## Key design decisions (and why)

- **Build failure does not block run, and one bad config does not block the rest
  of its stage.** `run_single_project()` always runs both stages. Inside
  `run_all_configs_for_stage()`, `run_stage()`'s non-zero return only affects
  `STAGE_PASSED`; it never breaks the loop. If you change either, update the
  README's "Notes / limitations".
- **A malformed section is reported and skipped; the other section still runs.**
  The count call fails with exit 2, the stage logs an error and returns, and
  `run_single_project()` continues.
- **Failed stage output → BOLD + UPPERCASE + red.** Output is piped through
  `tr '[:lower:]' '[:upper:]'`. This happens only on a non-zero exit, never on
  the info/success/warn lines. Tests and any future expectations must match the
  uppercase text.
- **Screen output and file output differ only in color codes.** `log()` echoes
  the colored string and writes a color-stripped copy (via
  `sed -E 's/\x1b\[[0-9;]*m//g'`) to `assignment_output.txt`. Don't author
  separate plain and colored messages per call site.
- **`.assignment_status.env` is the parent/child handoff.** Single-project
  mode always writes it, even on early returns. Parent mode sources it in a
  subshell, builds one line of `assignments_results.txt`, and deletes it. If you
  add or rename fields, update `write_status_file()`, the `source` block in
  `run_parent()`, and the README.
- **git pull only on `main`/`master`, and only ever a warning on failure.**
  A failed pull must never abort the run. The pull (and the reset before it) only
  happens when the checkout is `stale`; see "Git update check".
- **uv fallback stays resilient offline.** With uv on PATH, the runner commits
  to `uv run` for the whole run. Offline it fails with a resolution error, which
  is expected and is not masked: don't add a try-uv-then-python3 retry inside the
  runner. The test harness handles this case itself (see "Testing").

## Per-project time limit (collection mode)

`-t`/`--timeout` sets `TIMEOUT_MINUTES` (default 10, whole minutes, > 0). It is
enforced only by the parent in `run_parent()`, through `run_child_with_timeout()`.
The child pass is not given `-t`, so the time limit is never checked twice.

- The child pass and its watchdog each run as their own process group (`set -m`
  around the background jobs), so on timeout `kill -- -PGID` stops the scripts
  the child started too. The watchdog creates a marker file before it kills, and
  that marker, not the exit status, is how a timeout is detected (the status is
  128+ on a signal and can't be told apart from a script's own failure).
- A timeout is returned as `124`. The parent records `TIMED OUT` in
  `assignments_results.txt` and does not read a status file for that project.
- `RUNNER_TIMEOUT_SECONDS` overrides the limit in seconds. It is a test hook, so
  the suite can check timeouts in about two seconds. Don't document it as a user
  setting.
- In single-project mode `-t` is accepted and ignored, with a warning.

## Testing

`tests/run_tests.sh` is the test suite. Run it from anywhere. It needs bash
4.4+ (checked at startup), `git`, and python3. PyYAML is needed for the python3
path; uv is optional.

- Each test builds throwaway git projects under `mktemp -d`, runs the runner,
  and asserts on `assignment_output.txt`, `.assignment_status.env`,
  `assignments_results.txt`, and `calls.log`. Fixture scripts append to
  `calls.log` as `$0 $*`, so each test can check exactly which executions ran,
  and in what order.
- Use `write_file` / `write_script` for fixtures. They read content from stdin,
  so heredocs keep the closing marker at column 0.
- `run_runner` passes `< /dev/null` and calls `run_limited 120`, so a regression
  that reintroduces a blocking prompt fails the test instead of hanging.
  `run_limited` uses `timeout` or `gtimeout` if present. Otherwise it uses a
  small watchdog, because macOS has neither by default. Never call `timeout`
  directly in the harness: on macOS that produced exit 127 and nearly every
  test failed. `RUNNER_TESTS_FORCE_WATCHDOG=1` forces the watchdog path for
  testing.
- Helper checks call `"${HELPER_PY[@]}"`, which is the same interpreter the
  runner uses (`uv run ...` or `python3`). Calling bare `python3` there breaks
  when uv is the only interpreter with PyYAML.
- `uv_can_provide_pyyaml` decides whether the uv path can run. If uv is present
  but can't supply PyYAML, the suite prints a `SKIP` line and runs only the
  python3 path. It must say the uv path is untested. Don't turn that into a
  silent pass.
- When uv is usable, the suite runs twice: once with uv, once with uv removed
  hidden. `make_path_without_uv` builds the child's PATH: directories without
  uv are kept exactly as they are, and a directory that contains uv is replaced
  by a directory of symlinks to its other executables. Two things must hold:
  (1) don't symlink a venv's python3 into another directory, because Python
  finds `pyvenv.cfg` from the directory of the executable it was started through,
  and the venv (with PyYAML) is lost; (2) don't remove a directory that holds uv
  as a whole, because a directory shared by uv and bash or python3 (for example,
  `/opt/homebrew/bin`) would then hide those tools too, and on macOS the runner
  would be started by `/bin/bash` 3.2. The runner is always started with
  `$RUNNER_BASH`, resolved before PATH changes.
- **The env and git-update tests live in `run_tests.sh`.** They were first written as
  two standalone files (their own tiny harness) because the suite wasn't available; they
  were then ported into the suite and the standalone files removed. Idioms to keep:
  - git tests use `make_remote_project` (a real clone of a real bare remote, with the
    remote and seed under `$WORK/remotes`, outside any collection folder) and
    `push_upstream_file`. `src/gen.txt` is a *tracked* file that `run.sh` appends to, so
    `gen_lines` shows whether a reset happened. Don't make the "generated" file untracked:
    a reset never touches untracked files, so the test would pass vacuously.
  - env tests use `env_probe_script` (logs what the script sees of `ENVT_A..D`) and
    `env_saw`. Per-test variables are exported with `set_env` and removed with
    `clear_env`, the same export/unset idiom as `RUNNER_TIMEOUT_SECONDS`; don't prefix
    `VAR=x run_runner` (shell-dependent). Expected `%q` text comes from `bash_q`, because
    the probe is a bash script whatever shell runs the suite.
  - Everything new sticks to constructs the suite already uses, since it must also run
    under zsh 5.9. That path was not exercised when these were added (no zsh in the
    sandbox): run `zsh tests/run_tests.sh` before relying on it.
- Last verified (after the `env` and git-update changes): 250 checks passed on the
  python3 path. 15 further checks (`test_example_greeter`, `test_example_build_matrix`,
  `test_example_multi_module`, 5 each) **could not run** because `examples/` was not
  available; they passed before these changes. Not exercised: the uv path (no PyPI
  access) and zsh. The new tests were mutation-checked: ten deliberate bugs (five env,
  five git) each fail at least one test. One transient failure of
  `--timeout=N sets the limit` was seen once in about 25 runs and could not be
  reproduced in 8+ more; treat it as a possible timing flake in that test.

When you add a configuration form or a stage behavior, add a test for it in the
same change. Include a negative test (a rejected shape) if the change adds
validation.

## Things NOT to do

- Don't add `set -e` to `run_assignments.sh`. Failures (build.sh exiting
  non-zero, git pull failing, missing config) are expected outcomes, and
  `set -e` would abort the run.
- Don't parse YAML in bash (`grep`/`awk` hacks included). `yaml_helper.py` is
  the single source of truth for config parsing.
- Don't rename `.assignment_status.env` or change its format without grepping for
  both the writer and the `source` block in `run_parent`.
- Don't collapse the per-config `--index` / `--stdin-index` loop into one
  "dump everything" call. See "Why per-config" above.
- Don't let scripts inherit the runner's stdin. Give them the configured file or
  `/dev/null`.
- Don't let a config validation error fail silently or turn into "0 configs".
  Nothing is run, the error is named, and the exit is 2.
- Don't add a stdin-related feature that puts input into a bash variable or an
  argv element. Secrets and blank lines both need the file route.
- Don't reset unconditionally, don't treat `unknown` as `stale`, and don't turn the
  `is-ancestor` check into an equality check. See "Git update check".
- Don't use the `stdin`, `args` or `env` keys as flag names. They're reserved, and the
  README says so.
- Don't `export` environment values in the runner, don't check `required`/`default`
  with `${!name}`, and don't write environment values to the log. See "Environment
  variables".
- Don't pick a module by matching the project folder name. Only `current` is the
  default, and `-m` is the explicit choice. The README's module table and the
  tests depend on this.
