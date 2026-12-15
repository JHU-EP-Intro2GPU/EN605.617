#!/usr/bin/env bash
#
# tests/test_env.sh - tests for the "env" configuration (required / default /
# override), at the top-level, module and configuration levels.
#
# Standalone: it does not use the helpers in tests/run_tests.sh.
# Needs bash 4.4+, git, and python3 (PyYAML via uv, or installed in python3).
#
#   tests/test_env.sh
#
# If uv is installed and can supply PyYAML, the runner is exercised through
# `uv run`. Otherwise the python3 path is used and the uv path is NOT tested;
# the header says which one ran.

set -u

if [ "${BASH_VERSINFO[0]}" -lt 4 ] || { [ "${BASH_VERSINFO[0]}" -eq 4 ] && [ "${BASH_VERSINFO[1]}" -lt 4 ]; }; then
    echo "tests/test_env.sh needs bash 4.4 or newer; this is ${BASH_VERSION}." >&2
    exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNNER="$ROOT/run_assignments.sh"
HELPER="$ROOT/yaml_helper.py"
RUNNER_BASH="$(command -v bash)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
RUNNER_ARGS=()

# ---- choose the interpreter (same rule as the runner: uv if it can work) -----

make_path_without_uv() {
    # Keep every PATH entry as is, except one holding uv: that one is replaced
    # by a directory of symlinks to its other executables.
    local out="" dir f shim base
    local IFS=:
    for dir in $PATH; do
        if [ -x "$dir/uv" ]; then
            shim="$(mktemp -d "$TMP/pathshim.XXXXXX")"
            for f in "$dir"/*; do
                base="$(basename "$f")"
                [ -f "$f" ] && [ -x "$f" ] || continue
                [ "$base" = uv ] || [ "$base" = uvx ] && continue
                ln -s "$f" "$shim/$base"
            done
            dir="$shim"
        fi
        out="$out:$dir"
    done
    echo "${out#:}"
}

if command -v uv >/dev/null 2>&1 && uv run --project "$ROOT" python3 -c 'import yaml' >/dev/null 2>&1; then
    HELPER_PY=(uv run --project "$ROOT" python3)
    RUN_PATH="$PATH"
    echo "Interpreter: uv run (the python3 fallback is NOT tested in this run)"
elif python3 -c 'import yaml' >/dev/null 2>&1; then
    HELPER_PY=(python3)
    RUN_PATH="$(make_path_without_uv)"
    echo "Interpreter: python3 (the uv path is NOT tested in this run)"
else
    echo "No usable interpreter: need uv (with network or a warm cache) or python3 with PyYAML." >&2
    exit 1
fi

TIMEOUT=()
for t in timeout gtimeout; do
    if command -v "$t" >/dev/null 2>&1; then TIMEOUT=("$t" 120); break; fi
done

# ---- tiny harness ---------------------------------------------------------------

ok()   { PASS=$((PASS + 1)); }
bad()  { FAIL=$((FAIL + 1)); echo "  FAIL: $1"; }
check() {  # check "description" command...
    local what="$1"; shift
    if "$@" >/dev/null 2>&1; then ok; else bad "$what"; fi
}
section() { echo "- $1"; }

# A fixture script: logs its label, arguments, and what it sees of A B C D.
FIXTURE="$TMP/fixture.sh"
cat > "$FIXTURE" <<'EOF'
#!/usr/bin/env bash
{
    printf '%s' "$(basename "$0")[$*]"
    for v in A B C D; do
        if [ -n "${!v+x}" ]; then printf ' %s=%q' "$v" "${!v}"; else printf ' %s=<unset>' "$v"; fi
    done
    echo
} >> ../calls.log
EOF

mkproj() {  # mkproj NAME -> prints the project directory
    local d="$TMP/$1"
    mkdir -p "$d/src"
    cp "$FIXTURE" "$d/src/run.sh"
    cp "$FIXTURE" "$d/src/build.sh"
    chmod +x "$d/src/run.sh" "$d/src/build.sh"
    ( cd "$d" && git init -q -b main && git config user.email t@t && git config user.name t \
        && git add -A && git commit -qm init )
    echo "$d"
}

write_cfg() { cat > "$1/assignment_config.yaml"; }   # write_cfg DIR < yaml

# The runner gets ONLY the variables given as arguments (plus HOME and PATH), so
# the tests control exactly what is and is not in its environment.
run_runner() {  # run_runner DIR [VAR=value ...]
    local dir="$1"; shift
    ( cd "$dir" && "${TIMEOUT[@]}" env -i HOME="$HOME" PATH="$RUN_PATH" "$@" \
        "$RUNNER_BASH" "$RUNNER" "${RUNNER_ARGS[@]}" ) < /dev/null > "$dir/stdout.txt" 2>&1
}

called()    { grep -qF -- "$2 " "$1/calls.log" 2>/dev/null; }
not_called(){ ! called "$@"; }
saw() {     # saw DIR LABEL TOKEN: the call LABEL logged TOKEN, e.g. A=x
    local line
    line="$(grep -F -- "$2 " "$1/calls.log" 2>/dev/null | head -1)"
    [[ " $line " == *" $3 "* ]]
}
out_has()   { grep -qF -- "$2" "$1/assignment_output.txt"; }
out_lacks() { ! grep -qF -- "$2" "$1/assignment_output.txt" && ! grep -qF -- "$2" "$1/stdout.txt"; }
status_is() { grep -qx -- "$2" "$1/.assignment_status.env"; }

# ---------------------------------------------------------------------------------
section "override is temporary: set for that configuration only"
P="$(mkproj override-temp)"
write_cfg "$P" <<'EOF'
modules:
  - name: current
    folder: src
    run:
      - args: [one]
        env: {override: {A: x}}
      - args: [two]
EOF
run_runner "$P"
check "config 1 sees A=x"                 saw "$P" 'run.sh[one]' 'A=x'
check "config 2 does not see A"           saw "$P" 'run.sh[two]' 'A=<unset>'
check "env is not turned into a --env flag" called "$P" 'run.sh[one]'

section "override replaces an existing value, and the old one is back afterwards"
P="$(mkproj override-existing)"
write_cfg "$P" <<'EOF'
modules:
  - name: current
    folder: src
    run:
      - args: [one]
        env: {override: {A: new}}
      - args: [two]
EOF
run_runner "$P" A=orig
check "config 1 sees the override"        saw "$P" 'run.sh[one]' 'A=new'
check "config 2 sees the original value"  saw "$P" 'run.sh[two]' 'A=orig'
check "the log says A was overridden"     out_has "$P" 'overridden for this run: A'

section "default: set only when the variable does not exist"
P="$(mkproj default)"
write_cfg "$P" <<'EOF'
modules:
  - name: current
    folder: src
    run:
      - args: [x]
        env: {default: {A: dflt, B: dflt, C: dflt}}
EOF
run_runner "$P" B=mine C=
check "unset A gets the default"          saw "$P" 'run.sh[x]' 'A=dflt'
check "set B keeps its own value"         saw "$P" 'run.sh[x]' 'B=mine'
check "set-but-empty C stays empty"       saw "$P" 'run.sh[x]' "C=''"
check "the log says which default applied" out_has "$P" 'default applied: A'
check "the log says which were kept"       out_has "$P" 'already set, default not used: B, C'

section "required: present runs, and the value is never logged"
P="$(mkproj required-ok)"
write_cfg "$P" <<'EOF'
modules:
  - name: current
    folder: src
    run:
      - args: [x]
        env: {required: [A]}
EOF
run_runner "$P" A=topsecret-xyz
check "the script ran and received A"     saw "$P" 'run.sh[x]' 'A=topsecret-xyz'
check "the log names A as found"          out_has "$P" 'required, found: A'
check "the value is not in the log or the screen output" out_lacks "$P" 'topsecret-xyz'
# (the fixture itself writes the value to calls.log, which is not a runner log)

section "required: missing fails that configuration only"
P="$(mkproj required-missing)"
write_cfg "$P" <<'EOF'
modules:
  - name: current
    folder: src
    run:
      - args: [first]
      - args: [needs]
        env: {required: [A, B]}
      - args: [last]
EOF
run_runner "$P"
check "configurations before and after still ran" bash -c "grep -qF 'run.sh[first] ' '$P/calls.log' && grep -qF 'run.sh[last] ' '$P/calls.log'"
check "the failing one did not execute"   not_called "$P" 'run.sh[needs]'
check "the error names every missing variable" out_has "$P" 'not set (or empty): A, B'
check "it counts as failed (2 of 3)"      status_is "$P" 'RUN_PASSED=2'
check "total is still 3"                  status_is "$P" 'RUN_TOTAL=3'
check "the summary line says 2/3"         out_has "$P" 'RUN summary: 2/3 configurations succeeded'

section "required: an empty value counts as missing"
P="$(mkproj required-empty)"
write_cfg "$P" <<'EOF'
modules:
  - name: current
    folder: src
    run:
      - args: [x]
        env: {required: A}
EOF
run_runner "$P" A=
check "not executed"                      not_called "$P" 'run.sh[x]'
check "A is reported"                     out_has "$P" 'not set (or empty): A'

section "required is judged against the environment, not the runner's shell variables"
P="$(mkproj shell-vars)"
write_cfg "$P" <<'EOF'
modules:
  - name: current
    folder: src
    run:
      - args: [x]
        env: {required: [MODULE]}
EOF
RUNNER_ARGS=(-m current)    # the runner sets a shell variable MODULE=current (not exported)
run_runner "$P"
RUNNER_ARGS=()
check "MODULE is not considered provided" not_called "$P" 'run.sh[x]'

section "levels: configuration beats module beats top level, entry by entry"
P="$(mkproj layers)"
write_cfg "$P" <<'EOF'
env:                                  # top level, shared by every module
  default: {A: top, B: top}
modules:
  - name: current
    folder: src
    env:
      default: {A: mod}                # beats the top-level default
    run:
      - args: [first]
      - args: [second]
        env: {override: {A: cfg}}      # beats the module level
      - args: [third]
        env: {default: {D: from-cfg}}
EOF
run_runner "$P"
check "module beats top level"            saw "$P" 'run.sh[first]' 'A=mod'
check "top level still supplies B"        saw "$P" 'run.sh[first]' 'B=top'
check "configuration beats module"        saw "$P" 'run.sh[second]' 'A=cfg'
check "config adds its own variable"      saw "$P" 'run.sh[third]' 'D=from-cfg'
check "and still inherits the others"     saw "$P" 'run.sh[third]' 'A=mod'

section "levels: a more specific entry replaces the mode, so required can be waived"
P="$(mkproj waive)"
write_cfg "$P" <<'EOF'
env:
  required: [A]
modules:
  - name: current
    folder: src
    run:
      - args: [strict]
      - args: [waived]
        env: {default: {A: fallback}}
EOF
run_runner "$P"
check "inherited required A fails when absent" not_called "$P" 'run.sh[strict]'
check "config-level default replaces it"  saw "$P" 'run.sh[waived]' 'A=fallback'

section "modules: a module's env applies only to that module"
P="$(mkproj module-scope)"
write_cfg "$P" <<'EOF'
modules:
  - name: current
    folder: src
    run:
      - args: [cur]
  - name: tools
    folder: src
    env: {override: {A: tools-only}}
    run:
      - args: [tl]
EOF
run_runner "$P"
check "default module has no A"           saw "$P" 'run.sh[cur]' 'A=<unset>'
rm -f "$P/calls.log"
RUNNER_ARGS=(-m tools)
run_runner "$P"
RUNNER_ARGS=()
check "-m tools gets the module's A"      saw "$P" 'run.sh[tl]' 'A=tools-only'

section "values arrive exactly as written"
P="$(mkproj values)"
write_cfg "$P" <<'EOF'
modules:
  - name: current
    folder: src
    run:
      - args: [x]
        env:
          override:
            A: 'a "b" $HOME ''c'' = d'
            B: "line1\nline2"
            C: null
            D: true
EOF
run_runner "$P"
check "quotes, \$HOME and = are not interpreted" saw "$P" 'run.sh[x]' "A=$(printf '%q' 'a "b" $HOME '"'"'c'"'"' = d')"
check "a newline survives"                saw "$P" 'run.sh[x]' "B=$(printf '%q' $'line1\nline2')"
check "null becomes empty"                saw "$P" 'run.sh[x]' "C=''"
check "true is written lowercase"         saw "$P" 'run.sh[x]' 'D=true'

section "build configurations get env too, independently of run"
P="$(mkproj build-env)"
write_cfg "$P" <<'EOF'
modules:
  - name: current
    folder: src
    build:
      - args: [b]
        env: {override: {A: for-build}}
    run:
      - args: [r]
EOF
run_runner "$P"
check "build sees its A"                  saw "$P" 'build.sh[b]' 'A=for-build'
check "run does not"                      saw "$P" 'run.sh[r]' 'A=<unset>'

section "invalid env: reported, that section skipped, the other section still runs"
P="$(mkproj bad-config-env)"
write_cfg "$P" <<'EOF'
modules:
  - name: current
    folder: src
    build:
      - args: [b]
    run:
      - args: [r]
        env: {defaults: {A: 1}}
EOF
run_runner "$P"
check "build still ran"                   called "$P" 'build.sh[b]'
check "run did not"                       not_called "$P" 'run.sh[r]'
check "the typo is named"                 out_has "$P" "unknown key(s): defaults"
P="$(mkproj bad-module-env)"
write_cfg "$P" <<'EOF'
modules:
  - name: current
    folder: src
    env: {required: 5}
    build:
      - args: [b]
    run:
      - args: [r]
EOF
run_runner "$P"
check "a bad module-level block stops both stages" bash -c "[ ! -e '$P/calls.log' ]"
check "and says where"                    out_has "$P" "'required' must be a list of variable names"

section "collection mode: each project is judged on the environment it inherits"
C="$TMP/collection"; mkdir -p "$C"
for n in p1 p2; do
    d="$(mkproj "collection/$n")"
done
write_cfg "$C/p1" <<'EOF'
modules:
  - name: current
    folder: src
    run:
      - args: [x]
        env: {required: [A]}
EOF
write_cfg "$C/p2" <<'EOF'
modules:
  - name: current
    folder: src
    run:
      - args: [x]
        env: {required: [B]}
EOF
run_runner "$C" A=1
check "p1 (A provided) is OK"             grep -qx 'p1 | config: yes | build: none | run: OK (1/1)' "$C/assignments_results.txt"
check "p2 (B missing) is FAILED"          grep -qx 'p2 | config: yes | build: none | run: FAILED (0/1)' "$C/assignments_results.txt"

section "yaml_helper.py --env-index"
P="$TMP/helper"; mkdir -p "$P"
write_cfg "$P" <<'EOF'
env: {required: [R]}
run:
  - args: [x]
    env: {override: {O: v}}
EOF
got="$("${HELPER_PY[@]}" "$HELPER" "$P/assignment_config.yaml" run --env-index 0 | tr '\0' '|')"
check "triples are MODE|NAME|VALUE"      [ "$got" = "required|R||override|O|v|" ]
"${HELPER_PY[@]}" "$HELPER" "$P/assignment_config.yaml" run --env-index 5 >/dev/null 2>&1; rc=$?
check "out-of-range index exits 2"        [ "$rc" -eq 2 ]
"${HELPER_PY[@]}" "$HELPER" "$P/assignment_config.yaml" run --env-index >/dev/null 2>&1; rc=$?
check "missing index value exits 1"       [ "$rc" -eq 1 ]
for case_ in \
    "typo key|run:\n  - env: {defaults: {A: 1}}" \
    "bad name|run:\n  - env: {override: {\"1BAD\": x}}" \
    "same name in two modes|run:\n  - env: {required: [A], default: {A: 1}}" \
    "same name twice|run:\n  - env: {required: [A, A]}" \
    "list value|run:\n  - env: {override: {A: [1, 2]}}" \
    "env not a mapping|run:\n  - env: [A]"; do
    printf '%b\n' "${case_#*|}" > "$P/bad.yaml"
    "${HELPER_PY[@]}" "$HELPER" "$P/bad.yaml" run --count >/dev/null 2>&1; rc=$?
    check "rejected (exit 2): ${case_%%|*}" [ "$rc" -eq 2 ]
done

# ---------------------------------------------------------------------------------
echo
echo "$PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
