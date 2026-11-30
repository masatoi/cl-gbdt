# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Agent Guidelines

@prompts/repl-driven-development.md
@prompts/common-lisp-expert.md
@prompts/cl-spec-driven-development.md

### How this project is developed

This project is developed with cl-mcp's tools, the way `cl-mcp`'s own CLAUDE.md says it
develops itself. Lisp code operations — searching, reading, editing, evaluating, and
running one test — go through them. **There is no Bash fallback for those operations.**

Start every session with **`fs-set-project-root`**, this repository's path.
`repl-driven-development.md` calls it the critical initial step and it is the easiest
thing here to skip. `pool-status` is worth a call too, as a positive confirmation that a
worker is there, but it is not a permission gate — see below.

**When the cl-mcp tools are unavailable, stop and ask; do not develop around them.** They
are unavailable in two ways, and either is sufficient evidence on its own:

- **Not registered at all.** The server must be up *before* Claude Code starts, or the
  tools are never offered — see [MCP Setup](#mcp-setup). In that session `pool-status`
  cannot be called either, so it is not the test for this; the tools' absence is.
- **A call fails**, because the server died mid-session.

In both cases: say so, and ask the user to start the server. Do not substitute `Grep`,
`Read`, `Edit` or shell tools for the table below and carry on — a Lisp change made that
way skips the REPL loop this project develops through, and the session that did it will
report success without ever having been in a position to earn it. Work that needs none of
those tools is not blocked: `git` and `gh`, the Bash gates in
[Testing & Linting](#testing--linting), and non-Lisp files are all still fine while the
server is down, so say which of those you can still do while asking.

The failure this section exists to prevent has already happened once, in the other
direction: a whole feature branch developed through `Bash`, `grep`, `sed` and `awk` with
the server **up** the entire time and never queried.

| Instead of | Use |
|---|---|
| `grep`/`rg` over `.lisp` | `clgrep-search` |
| `cat`/`head`/`sed`/`awk` over `.lisp` | `lisp-read-file` |
| `Read` on a 1200-line source to see one function | `lisp-read-file` with `name_pattern="^that-function$"` |
| editing a `defun`/`defmethod` | `lisp-edit-form`, or `lisp-patch-form` for a sub-form |
| re-running a whole suite to check one change | `run-tests` with `test:` or `tests:` |

**Shell is for** `git` and `gh`, the gates in [Testing & Linting](#testing--linting),
`mallet`, and anything asked for directly. `Read`/`Edit`/`Write` remain right for
non-Lisp files — Markdown, YAML, this file.

**This split has to reach implementation plans and subagent briefs**, because that is
where it failed rather than here. A plan that writes out `ros run …`, `grep`, `sed` and
`awk` as *the way to do the work* hands that shape to every subagent it dispatches,
whatever this file says. Name the tool for anything in the table above; reserve exact
command lines for the gates, where the exact command is the point.

### How those prompts apply here

The three prompts were imported from the `cl-mcp` project and describe *its*
environment, not this one. Where they conflict with this file, **this file wins**:

- **cl-mcp tools come from a server that can be down**, where the prompt assumes they are
  always present. They are served by the HTTP server declared in `.mcp.json` — see
  [MCP Setup](#mcp-setup). What follows from their absence is in the section above, and it
  is *not* the shell fallback the prompt's own environment can assume: here, stop and ask.
  The **EXPLORE → EXPERIMENT → PERSIST → VERIFY** loop is not optional either — prototype
  in the REPL, then persist to `src/` — which is the other reason there is nothing to fall
  back to.
- **The test framework is rove**, matching the prompt's assumption, so `run-tests` and
  `(rove:run-test ...)` work as described.
- **Spec declarations import from `cl-spec/definitions`.** The executable bundle in
  `cl-gbdt.asd` depends on the public `cl-spec/check-it` system. Use the examples in
  [CONTRIBUTING.md](CONTRIBUTING.md#running-the-executable-specifications) for this project.
- **FFI is expected.** LightGBM and XGBoost are C libraries; `common-lisp-expert.md`'s
  portable-CL guidance yields to whatever CFFI needs (raw pointers, foreign arrays,
  manual lifetime management). Wrap unsafe foreign calls, don't avoid them.

The style rules in `common-lisp-expert.md` (Google CL Style Guide, 2-space indent,
≤100 columns, lisp-case naming, `;;;`/`;;`/`;` comment hierarchy) do apply.

## Project Overview

`cl-gbdt` is a Common Lisp wrapper library for gradient boosting decision tree
implementations — **LightGBM** and **XGBoost** — exposing a single shared high-level API
over both backends.

**Status: functional.** `cl-gbdt/tests/functional` exercises both native
backends through the unified API. The unit suite runs without shared libraries.
The separate `cl-gbdt/tests/conformance` suite exercises the reusable conformance
runner with an independent backend in a fresh image.

**An optional executable-specification bundle sits beside the tests.** `specs/` holds cl-spec
Function Specs and Properties about the pure helpers (`normalize-parameters`,
`contrib-shape`, the custom-objective helpers) and the training report
(`training-report-from-history` and the two report constructors, via `object-of`).
`cl-gbdt/specs` registers them with `cl-spec/definitions`. `cl-gbdt/tests/specs` runs every one
at seed 42 and is a CI gate. Nothing a user loads depends on either -- only `specs/**` and
`tests/specs/**` name a cl-spec package -- but both need cl-spec, which is not in Quicklisp:
`./tools/fetch-cl-spec.sh` fetches it at the pinned revision. Load `cl-gbdt/specs/check-it`
to run one with `spec-check`. What the bundle covers, what cl-spec could not yet express, and
the `*print-case*` bug the bundle found in `normalize-parameters` (fixed) are in
`docs/cl-spec-dogfooding.md`.

**Each backend is two systems.** `cl-gbdt/<backend>` is that backend's **Layer 1 alone**:
`src/<backend>/native.lisp` (the `%`-functions, over raw pointers) over the generated
`c-api.lisp`, plus `src/<backend>/classes.lisp` (the backend's CLOS types,
`register-backend`, and the `initialize-backend`/`shutdown-backend` pair that opens and
closes the shared library), plus `src/<backend>/api.lisp` (the finished operations: each
takes a backend or a handle, does the whole job, and hands back a handle or a result),
published by `src/<backend>/all.lisp`.
`cl-gbdt/<backend>/unified` adds the portable methods in
`src/<backend>/protocol.lisp` and core `cl-gbdt`, aggregated by
`src/<backend>/unified.lisp`. Anything calling `cl-gbdt:train` loads `/unified`.
With core and Layer 1 loaded, calling a portable generic before loading
`/unified` signals `backend-methods-not-loaded`, which names the system to load.
`tools/ci/check-layer-separation.lisp` fails the build if a Layer 1 file's dependency closure
ever reaches `cl-gbdt/src/protocol`, the training files, or the bare `cl-gbdt`.
**A Layer 1 caller trains, predicts, persists, reports and reads a dataset straight from a
file**, both backends: `create-dataset`, `create-booster`, `update-one-iteration`, `predict`,
`free-dataset`, `free-booster`, `save-model`, `load-model`, `model-to-string`,
`feature-importance`, `evaluation`, `dataset-num-rows`, `dataset-num-features` and
`create-dataset-from-file` -- fourteen operations -- are published from
`api.lisp` and proven with no unified API in the image by
`tests/functional/{lightgbm,xgboost}-standalone.lisp`, each of which names its backend's
public package and no other system **of this project** -- `rove` aside, they declare
nothing. Twelve of the thirteen methods delegate their whole procedure to these; `train`
calls `create-booster` for its whole construction only -- its loop still calls
`native.lisp`'s functions directly rather than `api.lisp`'s `update-one-iteration`, which
would re-check every handle on every iteration -- and is the one that also writes the best
iteration back afterward, through the internal
`%set-booster-best-iteration` in `src/handle.lisp`, once its loop ends. The delegation left
the unified API's own behaviour alone but for one ordering, recorded in both backends'
`predict` docstrings:
`predict` now refuses a bad `:kind` *below* its `:missing` gate and its `:best` resolution
rather than above them, so a call wrong in two ways at once gets a typed `cl-gbdt` condition
where an untyped `sb-kernel:case-failure` used to escape. What a Layer 1 caller still cannot
do is the training report, early stopping and the `:objective`/`:evaluation` callbacks, which
are `train`'s own concepts and stay Layer 2.

`train` returns a `training-report`
as its secondary value, and takes `:record-history` (default `t`) to turn the per-iteration
recording that fills it off -- recording roughly doubles LightGBM's `train` time, and on
XGBoost it also makes a `:valid-sets` entry the library cannot evaluate fail `train` outright
(see `docs/user-guide/training.md`'s Training report section). `train` also takes
`:early-stopping` to end
a run once a watched metric stops improving, and `predict`, `save-model` and
`model-to-string` accept `:num-iteration :best` to resolve against the iteration it
picked -- see `docs/user-guide/training.md`'s Training report section for both. `make-dataset`
and
`predict` also accept a `csr-matrix` (built by `make-csr-matrix`) wherever they accept a
dense matrix, gated on the `:sparse-input` capability that both vendored backends answer
true; XGBoost's sparse `predict` serves `:normal` and `:raw` only, and an absent CSR entry
means `0.0` to LightGBM but *missing* to XGBoost -- see `docs/user-guide/data-and-prediction.md`'s
Sparse input section. `make-csr-matrix` also takes `:implicit-value`, the caller's declaration
of what an absent entry means in their own data -- `NIL` (undeclared, the default), a `zerop`
real, `:missing`, or `:none` (nothing is absent) -- and `make-dataset` and `predict` each refuse
a declaration the backend does not match with `unsupported-argument`, before any foreign call;
an undeclared matrix is checked by neither. `make-dataset` and `predict` also take `:missing`,
the value in the caller's
own data that means missing, gated on the `:missing-value` capability that only XGBoost
provides -- LightGBM signals `capability-unavailable` for any non-`NIL` value, a `NaN`
included, since its C API has no missing-value key at all, and XGBoost compares the
sentinel against the data at single precision -- see `docs/user-guide/data-and-prediction.md`'s
Missing values section. `make-dataset` also takes `:categorical-features`, the 0-based columns
that hold
categories rather than quantities, gated on the `:categorical-features` capability that
both backends provide; `predict` takes no such argument, the trained trees already
carrying the category sets they split on, and XGBoost's `tree_method` must be `hist` or
`approx` since `exact` refuses categorical splits, at `train` rather than `make-dataset`
-- see `docs/user-guide/data-and-prediction.md`'s Categorical features section. `predict` also
returns the shape
the backend states for the result it just wrote as a second value -- a list of integers in
`array-dimensions` order, or `NIL` where the backend states none -- gated on the
`:prediction-shape` capability that both backends provide; XGBoost reads its own
`out_shape`/`out_dim` back from the library and states it verbatim, while LightGBM has no
such call and derives what it can, stating `NIL` for `:leaf-index` -- see
`docs/user-guide/data-and-prediction.md`'s Prediction shape section. `train` also takes
`:objective`, a function
that turns the current raw scores into a gradient and a Hessian so a run boosts against the
caller's own loss, gated on the `:custom-objective` capability that both backends provide;
LightGBM flattens the array group-major and XGBoost row-major, the wrapper absorbing the
difference, and on LightGBM `:objective` overrides any `objective` in `:parameters` -- all
five spellings that library honours, its `objective_type`, `app`, `application` and `loss`
aliases included -- forcing it to `"none"`, since `LGBM_BoosterUpdateOneIterCustom` refuses to
run while the booster holds an objective function at all; a non-`NIL` `:objective` that is not
a `function` signals `unsupported-argument` on both backends before any foreign call. What the
objective RETURNS is checked for shape only -- `double-float`, `single-float` and a general
array of reals all train the same model, and a non-real element signals
`unsupported-element-type` where the buffer is written -- and because the objective is the
only caller code inside `train`'s loop, `train` re-runs its own dataset and backend checks
the moment it returns, so an objective that frees the training set gets
`released-handle-error` instead of a memory fault -- see
`docs/user-guide/custom-training.md`'s Custom objective section. `train` also takes
`:evaluation`, a function
called once per dataset per iteration, after that iteration's update, with that dataset's
`predict :kind :normal` scores and the dataset's index -- 0 the training set, N+1 the Nth
`:valid-sets` entry, the numbering `:early-stopping`'s `:dataset` key already uses -- and that
returns a metric name and a real or `NIL` value -- a real one recorded as a `double-float`,
coerced where the entry is built so every series holds what `training-series-values` documents,
and one too large for a `double-float` recorded as the signed infinity by the same
`handler-case` wrap `src/config/missing-value.lisp`'s `%rational-json` uses, so the stored
value does not depend on whether the platform traps `:overflow`
-- gated on the `:custom-evaluation` capability
that both backends provide, LightGBM out of a probe and XGBoost out of a declaration since its
one required C function needs no optional-symbol check; the values become their own report
series, appended after the library's own for the same iteration so `evaluation`'s own pairs
stay a prefix of `training-report-series`, and are watchable by `:early-stopping` under the
name `:evaluation` returned with nothing else to arrange. Refused, on both backends and before
any foreign call, for `:record-history nil` and a non-`function` value -- a symbol included,
since `funcall` would resolve it afresh each iteration against whatever global definition was
then in force -- and refused mid-run for a name that is not a string, a value that is neither
a real nor `NIL`, a name colliding with a library metric at the same dataset index (caught at
the end of the first iteration), and a name that CHANGES at a given index between iterations:
one name per dataset index is required for the whole run, since a series is keyed by the
(index, name) pair and a varying name would make series that are shorter than the run, or --
when it varies into a library metric's name, which the first-iteration collision check cannot
reach -- longer than it. A name REWRITTEN IN PLACE is refused on the same terms and could not
have been caught by the pin alone: the name is `copy-seq`d into the entry and both call sites
take it back out of that entry for the pin and the collision check, so the caller's own string
object reaches neither them nor the history -- see `docs/user-guide/custom-training.md`'s
Custom evaluation section. Core
`cl-gbdt` still loads, and is still tested, without
either `liblightgbm.so` or `libxgboost.so` present: a shared library is opened only by
an explicit `open-backend` call, from whichever backend system you load on top of the
core. See `README.markdown`'s Quick start section for a worked example, and its Systems section for
the system table.

Most systems use `:class :package-inferred-system`. ASDF derives dependencies
from each source file's `uiop:define-package` clauses. The reusable
`cl-gbdt/conformance` system declares `conformance/suite.lisp` explicitly with
`:components` in `cl-gbdt.asd`. The leaf-system check discovers package-inferred
sources under `src/`, `tests/` and `specs/`. The source-reachability check
scans those roots plus `conformance/`.

### Package-inferred-system rules this project relies on

These are non-obvious enough, and costly enough to get wrong silently, that they are
worth stating explicitly rather than leaving them to be rediscovered:

- **A package-inferred file's package name must equal its path from the repository root**,
  `/`-separated, lower case, extension dropped — `src/lightgbm/c-api.lisp` must declare
  `#:cl-gbdt/src/lightgbm/c-api`. Nothing enforces this at compile time by itself;
  `tools/ci/check-leaf-systems.lisp` is the check that does (see below).
- **Rove discovers a package-inferred-system's tests only through dependencies whose
  names have the system's own name as a literal string prefix**
  (`system-component-p` in `rove/core/suite/file.lisp`). This is why the functional
  test system is named `cl-gbdt/tests/functional` and not, say,
  `cl-gbdt/functional-tests` — the latter is not a prefix match and rove would report
  "0 tests completed" without erroring.
- **`(:import-from #:pkg)` naming zero symbols is the deliberate way to declare a
  dependency** for a file that only ever calls `pkg`'s functions package-qualified
  (`pkg:some-function`) and imports no bare symbols. Leaving the clause out instead
  loads correctly only when something else happens to have loaded `pkg` first, and
  breaks the moment load order shifts.
- **`src/*/c-api.lisp` are generated and must never be hand-edited.** They are produced
  by `tools/regen.lisp` from vendored C headers (see `CONTRIBUTING.md`'s "Regenerating the
  bindings"). This is already enforced by `tests/bindings.lisp`'s
  `committed-bindings-match-their-committed-spec` test, which re-emits from the
  committed c2ffi spec and compares the result to the committed file byte-for-byte.
  `docs/API-REFERENCE.md` is generated the same way, from the docstrings `cl-gbdt`,
  `cl-gbdt/lightgbm` and `cl-gbdt/xgboost` export, by `tools/gen-api-reference.lisp` (see
  `CONTRIBUTING.md`'s "Regenerating the API reference"); `tools/ci/check-api-reference.lisp`
  is its
  byte-for-byte checker.

### The handle layer, and `with-pointer-ownership`

`src/handle.lisp` wraps every foreign dataset and booster pointer in a CLOS object
(`dataset`, `booster`), so free-once, use-after-free detection and the unfreed-handle
finalizer are written once rather than twice per backend. `make-handle` is what takes
ownership of a raw pointer; `release-handle` frees it exactly once and cancels the
finalizer.

**`with-pointer-ownership` is a public macro covering the window before `make-handle`
runs.** A creation call such as `LGBM_DatasetCreateFromMat` returns a live foreign
resource, but the code that follows it typically has more to do -- attaching a label, a
weight, feature names -- before a Lisp object exists to own the pointer. In that window
nothing in Lisp references the resource, so nothing will ever free it and no finalizer
will ever fire for it: a body that leaves by signalling, by `throw`, by `return-from`, or
simply by returning without taking ownership orphans it outright. The macro closes exactly
that gap, calling the free function it was given unless the body handed the pointer to a
handle:

```lisp
(with-pointer-ownership (raw #'%free-dataset-unchecked take-ownership)
  (%set-info-field raw "label" label)
  (take-ownership 'lightgbm-dataset backend :dataset))
```

It is an implementor's tool, not part of the everyday API -- a caller who only trains and
predicts never reaches for it. It is on `cl-gbdt`'s public surface all the same, via
`src/all.lisp`'s re-export-every-top-level-file rule, and policy section 14 makes anything
on that surface a compatibility obligation. A new backend, or any new code that builds a
handle from a fresh foreign pointer, should use it rather than an ad-hoc
`unwind-protect`. Any error the free function itself signals is discarded, so a failing
cleanup cannot replace the condition that caused the unwind (policy section 10).

### Floating-point trap masking around every foreign call

**Every method in `src/lightgbm/protocol.lisp`, `src/xgboost/protocol.lisp`,
`src/lightgbm/classes.lisp` and `src/xgboost/classes.lisp` that
calls into its shared library wraps its whole body in `with-foreign-float-traps-masked`**
(`cl-gbdt/src/foreign`), not just the specific call this was first found through -- the two
`classes.lisp` files hold `initialize-backend` and `shutdown-backend`, which open and close
the library and are as much foreign-reaching as any protocol method. The
same rule binds a **`defun` in `native.lisp`, `classes.lisp`, `api.lisp` or `protocol.lisp`
of a backend
once that backend's public package exports it** (the second `uiop:define-package` form in the
sibling `all.lisp`, per `tools/ci/check-float-traps.lisp`'s `:export`-clause check): such
a `defun` is a library-reaching entry point with no `defmethod` left to inherit a mask
from, so it must wrap its own whole body the same way -- LightGBM's
`booster-eval`/`booster-eval-names` and XGBoost's `evaluate-one-iteration` were the first
functions this applied to, all three in `native.lisp`; every exported `defun` in either
backend's `api.lisp` is one too -- fourteen operations on LightGBM, fifteen on XGBoost,
the extra one being `slice-model`, which lives there rather than in `native.lisp` because
it builds a booster handle and so must name the concrete class `classes.lisp` defines. All
four file names are globbed by that check's `+BACKEND-FILE-PATTERNS+`; a backend file
under some other name would be scanned by nothing.
SBCL enables the `:invalid`, `:divide-by-zero` and `:overflow` floating-point traps by
default on x86-64 and none of them on aarch64; LightGBM and XGBoost are C code written
and tested against the opposite (masked) convention, where an intermediate NaN or
infinity is data to keep working with, not a signal -- confirmed for XGBoost's
`multi:softprob` softmax normalization, which produced an uncaught
`floating-point-invalid-operation` mid-foreign-call on x86-64 only, before this macro
was added. Adding a raw foreign call inside an already-wrapped method or `defun` needs
nothing extra -- the existing body wrap already covers it -- but a **new** method, or a
**newly exported** `defun`, that reaches the shared library needs the same wrap around
its own whole body, or it silently reopens the gap on x86-64 while looking identical on
aarch64.

`tools/ci/check-leaf-systems.lisp` loads every leaf system alone, each in its own fresh
`ros run` subprocess, which is the only way to catch an undeclared dependency that
happens to be satisfied by load order in a shared image. Run it with:

```bash
ros run -- --non-interactive --load tools/ci/check-leaf-systems.lisp
```

It must report every leaf system as `PASS` (`N/N leaf systems load alone`).

## MCP Setup

Start the cl-mcp HTTP server on the port configured in the local `.mcp.json`.
The example uses the default port and enables the contract tools.

```lisp
(asdf:load-system :cl-mcp)  ; or (ql:quickload :cl-mcp)
(cl-mcp:start-http-server :port 3000 :tool-groups '(:cl-spec))
```

The server must be up *before* Claude Code starts, otherwise the `cl-mcp` tools will not
be registered for the session. Source lives at `~/cl-mcp`
(`~/.roswell/local-projects/cl-ai-project/cl-mcp`).

`.mcp.json` is machine-local configuration — keep it out of version control
(see `.gitignore`).

## Requirements

**ASDF 3.3.7 or newer.** Roswell ships 3.3.1, whose package-inferred-system dependency
scanner does not know the `:local-nicknames` clause and dies with `:LOCAL-NICKNAMES fell
through ECASE expression` on any system that reaches `src/regen/emit.lisp`. Install a
current one once:

```bash
ros install asdf
```

The test and lint workflows both install it before loading project systems.

## Testing & Linting

Two different activities live here. Conflating them is what turns checking one change
from a second into forty.

### The development loop — the MCP `run-tests` tool

Use `cl-gbdt/tests` for unit tests and `cl-gbdt/tests/functional` for tests that
call the shared libraries supplied by `./tools/fetch-libs.sh`. Run
`cl-gbdt/tests/conformance` in a fresh worker that has loaded neither built-in
adapter. While iterating, run **one test**.

```text
run-tests  system: "cl-gbdt/tests"
           test:   "cl-gbdt/tests/handle::booster-retains-best-iteration"
```

`test:` takes one fully-qualified name and `tests:` an array of them. Substitute whichever
`cl-gbdt/tests/*` package the test actually lives in — `cl-gbdt/tests` is a defsystem name
only, and no file defines a package by that name. A misspelled name fails loudly (`No test
found for …`) rather than reporting a green run of nothing.

Measured 2026-08-12: one layer 1 test 8 ms, one functional test 17 ms, against roughly 40 s
and 3 min for the corresponding whole suites through the gates below. `load-system` is the
tool for reloading after an edit, in preference to `repl-eval` with `asdf:load-system`.

**`run-tests`' `Passed:` count is not what this project's plans call assertions, and its
unit is not stable across its own two modes.** Measured on the layer 1 suite on 2026-08-13,
after the API-reference emitter's own tests/docgen.lisp joined the layer 1 suite:

| Where the number comes from | Layer 1 reads | Unit |
|---|---|---|
| `run-tests` on the whole system | 250 | `deftest` forms |
| `run-tests` with `test:` / `tests:` | 1, 2, 3 … | `testing` blocks |
| `tools/ci/run-tests.lisp` | 22 | test *files* |
| `grep -c "✓ "` minus one | 649 | assertions |

250 matches `grep -c '^(deftest' tests/*.lisp` exactly. The two MCP modes genuinely differ;
rove's source was not read to find out why. **Never write a `run-tests` count into a plan
as a gate** — it will not match what CI reports, and the final `✓ N tests completed` line
is why the assertion count is one less than a naive `grep -c`.

### The gates — Bash, and they stay Bash

`tools/ci/run-tests.lisp` calls `rove:run` directly and exits nonzero on failure.
The unit, functional and specification ASDF test operations return Rove's result
without signalling on failure, so `asdf:test-system` can return normally after
a failed test. The independent conformance test operation signals on failure.

Run these workflow commands in separate processes. The runner requires unit,
conformance and specification runs to open no foreign libraries, and the
functional run to open both backends.

#### Test workflow

```bash
CL_GBDT_TEST_SYSTEM=cl-gbdt/tests ros run -- --non-interactive \
  --load tools/ci/run-tests.lisp
CL_GBDT_TEST_SYSTEM=cl-gbdt/tests/conformance ros run -- --non-interactive \
  --load tools/ci/run-tests.lisp
./tools/fetch-cl-spec.sh
CL_GBDT_TEST_SYSTEM=cl-gbdt/tests/specs ros run -- --non-interactive \
  --load tools/ci/run-tests.lisp
# On macOS, install the OpenMP runtime with brew install libomp.
./tools/fetch-libs.sh
CL_GBDT_TEST_SYSTEM=cl-gbdt/tests/functional ros run -- --non-interactive \
  --load tools/ci/run-tests.lisp
ros run -- --non-interactive --load tools/ci/run-example-tests.lisp
```

`run-example-tests.lisp` runs every `examples/tests*.lisp` entry in a child SBCL
with ASDF 3.3.7 or newer. The runner uses `CL_GBDT_ASDF_BOOTSTRAP` when set, or
the newest suitable `asdf.lisp` in Roswell's installation directory.
[Example test setup](examples/README.md#setup)

#### Lint workflow

Make the pinned `mallet` and `trivial-glob` revisions available to ASDF.
The workflow finishes with a forced compile of the declared systems and
checks for compiler warnings and errors. [Lint workflow](.github/workflows/lint.yml)

```bash
./tools/fetch-cl-spec.sh
ros run -- --non-interactive --load tools/ci/lint.lisp
ros run -- --non-interactive --load tools/ci/check-leaf-systems.lisp
ros run -- --non-interactive --load tools/ci/check-source-reachability.lisp
ros run -- --non-interactive --load tools/ci/check-layer-separation.lisp
ros run -- --non-interactive --load tools/ci/check-layer-1-guards.lisp
ros run -- --non-interactive --load tools/ci/check-float-traps.lisp
ros run -- --non-interactive --load tools/ci/check-abi-blacklist.lisp
ros run -- --non-interactive --load tools/ci/check-binding-coverage.lisp
ros run -- --non-interactive --load tools/ci/check-api-reference.lisp
ros run -- --non-interactive --load tools/ci/check-functional-coverage.lisp
ros run -- --non-interactive --load tools/ci/check-doc-links.lisp
ros run -- --non-interactive --load tools/ci/check-support-matrix.lisp
```

Run both blocks before committing and at the end of tasks that use CI test
counts. Keep the command lists current when `tools/ci/` gains a script.

Use `ros run` to invoke SBCL in this environment.

Before committing:

```lisp
(asdf:compile-system :cl-gbdt :force t)  ; surfaces warnings
```

```bash
ros run -- --non-interactive --load tools/ci/lint.lisp
```

`mallet` alone does not check line length; `tools/ci/lint.lisp` adds the ≤100-column
check on top of it. Running mallet by itself is not equivalent.

## Code Style

- Follow the Google Common Lisp Style Guide
- 2-space indent, ≤100 columns
- Blank line between top-level forms
- Lower-case lisp-case: `my-function`, `*special*`, `+constant+`, `something-p`
- Docstrings required for public functions/classes
- Each file starts with `(in-package ...)`

## Repository Structure

```
src/          Core implementation and the binding emitter (src/regen/), one package
              per file; src/*/c-api.lisp are generated -- never hand-edit them
src/docgen/   The API-reference emitter (introspect.lisp, render.lisp, emit.lisp,
              all.lisp), development-only, published as cl-gbdt/docgen
conformance/  The reusable backend conformance runner (cl-gbdt/conformance)
tests/        Rove unit tests, tests/functional/ for real shared libraries,
              tests/conformance/ for the library-free adapter, and tests/specs/
              for the specs/ bundle at a fixed seed
examples/     Runnable open-data scripts and their child-process test suites
specs/        The optional cl-spec bundle: Function Specs and Properties, one package
              per file (cl-gbdt/specs); development-only, needs cl-spec
tools/ci/     The scripts CI actually runs: run-tests.lisp, lint.lisp,
              check-leaf-systems.lisp, check-source-reachability.lisp,
              check-layer-separation.lisp, check-layer-1-guards.lisp,
              check-float-traps.lisp, check-abi-blacklist.lisp, check-binding-coverage.lisp,
              check-api-reference.lisp, check-functional-coverage.lisp,
              check-doc-links.lisp, check-support-matrix.lisp, run-example-tests.lisp
tools/        regen.lisp (regenerates src/*/c-api.lisp), gen-api-reference.lisp
              (regenerates docs/API-REFERENCE.md), and the shell scripts they and CI call,
              among them fetch-cl-spec.sh, which fetches the pinned cl-spec
ffi-spec/     Vendored C headers and the c2ffi specs generated from them;
              BINDING-COVERAGE.md classifies every generated binding as wrapped,
              planned, or excluded, and is what answers "what of the C API does this
              wrap"
docs/         API-REFERENCE.md, generated -- never hand-edit it -- plus
              FUNCTIONAL-COVERAGE.md, which gives every published symbol a recorded
              position against the functional suite, cl-spec-dogfooding.md, what the
              specs/ bundle covers and what cl-spec could not yet express, and
              cl-gbdt-layered-api-implementation-policy.md, the design/policy record
prompts/      System prompts for AI agents (imported from cl-mcp)
```
