# Contributing

How to run cl-gbdt's test suites, what continuous integration checks, and how to regenerate the generated bindings and API reference.

## Running the tests

**First, once: ASDF 3.3.7 or newer is required.** Roswell ships 3.3.1, whose
`package-inferred-system` dependency scanner does not know the `:local-nicknames`
clause; loading any system that reaches `src/regen/emit.lisp` dies with
`:LOCAL-NICKNAMES fell through ECASE expression` before a single test runs.

```bash
ros install asdf
```

Then:

```lisp
(ql:quickload :cl-gbdt/tests)
(asdf:test-system :cl-gbdt/tests)
```

For a shell run with the same exit status as CI, use the project runner.

```bash
CL_GBDT_TEST_SYSTEM=cl-gbdt/tests ros run -- --non-interactive \
  --load tools/ci/run-tests.lisp
```

The unit suite needs no shared library. It uses the generated bindings' source
text, mock backends and in-process data structures. Rove's "N tests completed"
summary counts test files. The output also lists the individual `deftest` forms.

To run a single test from the REPL:

```lisp
(rove:run-test 'cl-gbdt/tests/backend::some-test-name)
```

### Running the backend conformance tests

`cl-gbdt/conformance` provides the reusable runner for third-party backends.
Run `cl-gbdt/tests/conformance` in a fresh process so it can verify that its
independent test adapter works without either built-in adapter loaded.

```bash
CL_GBDT_TEST_SYSTEM=cl-gbdt/tests/conformance ros run -- --non-interactive \
  --load tools/ci/run-tests.lisp
```

For a focused MCP run, use `run-tests` on that system in a fresh worker.
The functional suite also runs the reusable checks against the two native
adapters. [Testing a third-party backend](docs/user-guide/backends.md#testing-a-third-party-backend)

### Running the executable specifications

`specs/` holds an optional bundle of [cl-spec](https://github.com/masatoi/cl-spec) Function
Specs and Properties about the pure helpers and the training report. `cl-gbdt/specs`
registers them with `cl-spec/definitions`. The Rove suite `cl-gbdt/tests/specs` runs each
at seed 42. Every contract must complete its trial budget, reject zero inputs and check
each declared case. Every Property must pass all 200 trials. Nothing a user loads depends
on either, and neither needs a shared library -- but both need cl-spec, which is not in
Quicklisp. Fetch it once, at the revision this repository pins:

```bash
./tools/fetch-cl-spec.sh
```

It clones into `~/.roswell/local-projects/masatoi/cl-spec` (override with `CL_SPEC_DIR`, or
the revision with `CL_SPEC_REF`) and leaves an existing checkout there alone. Then:

```bash
CL_GBDT_TEST_SYSTEM=cl-gbdt/tests/specs ros run -- --non-interactive \
  --load tools/ci/run-tests.lisp
```

Rove should list `cl-gbdt/tests/specs/checks`. If it discovers zero test files, the gate
exits with an error. An older local Rove checkout can shadow the copy in Quicklisp.
The 2026-01-01 Quicklisp version ran the suite in the compatibility check.

In cl-mcp, enable the `cl-spec` tool group and load `cl-gbdt/specs/check-it` in the worker.
It loads the declarations and the public `cl-spec/check-it` system together.

```text
load-system       system: "cl-gbdt/specs/check-it"
spec-check        function: "cl-gbdt/src/config/prediction-shape:contrib-shape"
                  trials: 200  seed: "42"
spec-check-batch  symbol: "cl-gbdt/src/parameters:normalize-parameters"
                  trials: 200  profile: "normal"  seed: "42"
spec-check-input  function: "cl-gbdt/src/config/prediction-shape:contrib-shape"
                  arguments: [0, 2, 3]
run-tests         system: "cl-gbdt/tests/specs"
```

The batch checks the contract and all three Properties about `normalize-parameters`.
For a Properties-only run, use `spec-check symbol=...` with `profile="normal"`.
The concrete input selects the `:underivable` case. If the worker's registry lost the
definitions after `cl-spec:clear-registry` or binding a fresh `cl-spec:*registry*`,
`(cl-gbdt/specs/all:register-specifications)` reloads just the
specification files into it; do not reach for `asdf:load-system ... :force t`, which may
recompile cl-spec itself under live objects. The verified revisions and the original
seed-42 measurements are in the [cl-spec dogfooding log](docs/cl-spec-dogfooding.md).

## Running the functional tests

`cl-gbdt/tests/functional` is a separate system that calls the real LightGBM and
XGBoost shared libraries -- design doc section 12, layer 2. It exercises the raw FFI
directly: loading each library, reading its version, and running a small train/predict
round trip against a trivially separable dataset. Each round trip asserts more than
final prediction values -- every handle it creates is non-null, every output buffer's
length matches the row count, and the boosting iteration count reads back correctly --
and, as the property that ties the FFI plumbing together, that positive-label
predictions come back higher than negative-label ones.

This system is SBCL-only: both round trips pin arrays with `sb-sys` primitives
directly, unlike `src/data.lisp`'s `#+sbcl`-guarded idiom, and have no portable
fallback.

Run `./tools/fetch-libs.sh` first to vendor the libraries into `vendor/`.
Then run the functional suite through the project runner.

```bash
CL_GBDT_TEST_SYSTEM=cl-gbdt/tests/functional ros run -- --non-interactive \
  --load tools/ci/run-tests.lisp
```

Individual tests skip when their backend library is missing, naming
`./tools/fetch-libs.sh` in the skip message. The CI runner fails if either library
was never opened. `vendor/` is git-ignored, so a fresh clone has neither library.
Use `CL_GBDT_LIGHTGBM_LIB` and `CL_GBDT_XGBOOST_LIB` to point the suite at
system-wide installations.

## Continuous integration

Three workflow files below, though only two carry a badge above — a GitHub Actions badge
covers a whole workflow file, not a job, which is why the two badges report independently:

- The main job in `.github/workflows/test.yml` runs the unit suite, the independent
  conformance suite and the executable specifications in separate library-free
  processes. It then installs the backend libraries and runs the functional and
  example suites. This runs on Linux x86_64, Linux aarch64 and macOS aarch64,
  including macOS's `.dylib` discovery path.
- The same workflow's `version-matrix` job (task 4) reruns layer 2 -- only layer 2, since
  layer 1 needs no library and gains nothing from repetition -- against the endpoints of the
  recorded compatible-version range: LightGBM 4.0.0 and XGBoost 2.0.0, each against the other
  backend's pinned version. **It does not run on pull requests** -- each leg costs six to
  nine minutes, and adding two of them was enough, on a busy runner pool, to leave every job
  queued and get sibling jobs cancelled; what it checks changes when upstream releases, not
  when we commit, so it runs on push to master and weekly instead. Expect it after a merge,
  not on your PR. **XGBoost 1.7.0 is not one of the legs**, though it is the
  version-matrix table's failing row (see [Backend
  differences](docs/user-guide/backend-differences.md#where-the-two-backends-genuinely-differ)).
  It was added as a deliberately-red `continue-on-error` leg and then removed, because it
  never reached the test: the 1.7.0 wheel does not install on the runner, so the leg failed in
  `Fetch the backend shared libraries` and demonstrated nothing, at roughly six minutes and
  enough contention to get sibling jobs cancelled. The evidence for narrowing the range is the
  local run recorded in `src/version.lisp`'s docstring, not a red CI job — see that job's own
  header comment in `test.yml`, which is the record of the decision. The
  pinned versions (4.7.0/3.4.1) are already covered by the job above, so this job does
  not repeat them. **One platform only, Linux x86_64** -- the three-platform matrix above
  exists to catch platform-specific bugs (byte order, calling convention, `.dylib` vs `.so`
  discovery) in bindings generated once and committed; a library *version* difference is a
  property of the upstream C source, identical across every platform cl-gbdt runs on, so
  crossing this axis with all three platforms would have tripled the job's cost for no new
  information. Crossing the two axes fully was also rejected for the same reason -- a
  LightGBM version and an XGBoost version load two independent shared libraries with no
  interaction between them, so each axis's own endpoints are varied one at a time against the
  other's pinned version, not against each other's endpoints too.
- `.github/workflows/lint.yml` runs the static checks on Linux x86_64. It installs
  cl-spec because the dependency checks and forced compilation also cover the
  executable-specification systems.
- `.github/workflows/upstream.yml` asks PyPI once a week — and on every push to master —
  whether LightGBM or XGBoost has released, and answers in the same run whether cl-gbdt
  could take the new version. **It does not run on pull requests**, and it has no README
  badge: a red badge named `upstream` reads, to a visitor, as a broken library, where what
  it actually means is that the pin is one version behind. Its four jobs each mean one
  thing, so which job is red says which of four things happened — see
  [When the upstream workflow is red](#when-the-upstream-workflow-is-red) below.

Run the checks below before opening a pull request. The command blocks follow
the order of the separate workflows after checkout and Roswell setup.

### Test workflow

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

The example harness runs each `examples/tests*.lisp` entry in a child SBCL.
See the setup for providing current ASDF to the children.
[Example test setup](examples/README.md#setup)

### Lint workflow

Make `mallet` and `trivial-glob` available to ASDF at the commits pinned in
the lint workflow. The linter needs the current ASDF installed above.
[Lint workflow](.github/workflows/lint.yml)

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

The workflow then force-compiles the declared systems and fails on compiler
warnings or errors. [Compile step](.github/workflows/lint.yml)

Several of those are source scans rather than loads. `check-layer-separation.lisp` proves no
Layer 1 system reaches the unified API (see [Systems](README.markdown#systems));
`check-float-traps.lisp` proves
every backend `defmethod` and every publicly exported backend `defun` wraps its body in
`with-foreign-float-traps-masked`; and `check-abi-blacklist.lisp` proves no backend imports a
C entry point `ffi-spec/ABI-BLACKLIST.md` rules out, that every import a backend does make is
declared in its `*required-symbols*` or `*optional-symbols*`, and that every capability
either list declares is registered in `*known-capabilities*`.

`check-doc-links.lisp` resolves relative Markdown links in the guides it lists.
It resolves paths against the linking file's directory and checks heading fragments
using GitHub's slug rule. `check-support-matrix.lisp`
proves the CI-verified column of the README's supported-environments table names exactly
the versions CI actually runs -- the union of `ffi-spec/VERSIONS`'s pin and
`.github/workflows/test.yml`'s `version-matrix` job, checked in both directions, so a
version CI tests that the README omits fails as loudly as one the README claims and CI
does not. The "Also measured" column is deliberately outside its reach, being
hand measurement rather than anything a machine can re-derive. Both scripts fail the build
rather than warning, on the same terms as every check above them.

`tools/ci/run-tests.lisp` calls `rove:run` and turns a false result into a nonzero
process status. The unit, functional and specification ASDF `test-op` definitions
return Rove's result without signalling on failure, so a shell run using
`asdf:test-system` alone can exit successfully after test failures. The
independent conformance system's `test-op` explicitly signals on a false result.

The runner also checks test discovery and foreign-library use. The unit,
conformance and specification processes must open no shared library, and the
functional process must open both backend libraries. Rove can report a completed
suite even when library-dependent tests were skipped.

`tools/ci/lint.lisp` runs mallet and a separate column-width check.

**`tools/ci/check-leaf-systems.lisp` loads every leaf system alone, each in its own fresh
`ros run` subprocess.** This guards the principal risk this library's
`:package-inferred-system` layout carries: ASDF infers a file's dependencies *only* from its
`uiop:define-package` clauses — `:use`, `:import-from` (even one naming zero symbols), and
`:local-nicknames`. A file that calls, say, `cffi:defcfun` without naming `#:cffi` in one of
those clauses gets no declared dependency on CFFI; it loads correctly whenever something else
in the same image happened to load CFFI first, and breaks the moment load order shifts. Because
that failure is order-dependent, loading every leaf into one shared image — the obvious way to
"prove" they all load — proves nothing: the first file's load satisfies the next file's
undeclared dependency. Each leaf therefore gets a subprocess with a fresh image, where nothing
but what it declares is on hand.

For package-inferred files, **a leaf system's name is `cl-gbdt/` followed by its
path from the repository root, with the extension dropped**. For example,
`src/lightgbm/c-api.lisp` declares the package `cl-gbdt/src/lightgbm/c-api`. The
leaf checker finds all `.lisp` files under `src/`, `tests/` and `specs/`.
The source-reachability check scans those roots plus `conformance/`. The
`cl-gbdt/conformance` system loads `conformance/suite.lisp` through an explicit
`:components` entry in `cl-gbdt.asd`.

**On macOS the functional tests also need `brew install libomp`.** The macOS wheels link
against `@rpath/libomp.dylib` and, unlike the manylinux ones, do not vendor an OpenMP
runtime, so `dlopen` fails without it.

### When the upstream workflow is red

`.github/workflows/upstream.yml` runs four jobs, and the combination says which of four
things happened:

| `pin-is-current` | `drift` | `try` | What it means |
|---|---|---|---|
| pass | pass | skipped | The pin is current. Nothing to do. |
| **fail** | pass | pass | A new release exists and **the suite passes as-is**. |
| **fail** | pass | **fail** | A new release exists and **the suite does not pass as-is**. |
| **fail** | **fail** | skipped | A new release **changed a declaration cl-gbdt imports**. |
| \- | \- | \- | `discover` failed: **the detector could not look**. Never read this as "nothing changed". |

`discover` asks PyPI what the latest stable releases are and compares them with
`ffi-spec/VERSIONS`. `pin-is-current` fails when they differ. `drift` runs
`tools/check-upstream.lisp` against the *latest* tag rather than the pinned one. `try`
fetches the latest wheel and runs layer 2 against it, on the backends that are actually
behind — and only when `drift` was clean, since a changed declaration has already answered
the question.

**`pin-is-current` stays red until `ffi-spec/VERSIONS` is bumped.** There is no
acknowledgement file and no way to mark a release as skipped; that was chosen deliberately
over an annotation-only job, on the grounds that a weekly job summary nobody opens is the
same as no detector at all.

What to do when it is red:

1. **Read `drift` and `try` first.** They say whether the bump is safe, and a red
   `pin-is-current` on its own says nothing about that.
2. **If both are green**, perform the version bump: it is its own piece of work, and
   [Regenerating the bindings](#regenerating-the-bindings) below is the procedure. Bumping
   `ffi-spec/VERSIONS` alone is not enough — the vendored headers, the generated
   `src/*/c-api.lisp`, `ffi-spec/BINDING-COVERAGE.md`, `ffi-spec/ABI-BLACKLIST.md`,
   `src/version.lisp`'s recorded range and the README's supported-environments table all
   move with it, and `tools/ci/check-support-matrix.lisp` will fail until the last of them
   does.
3. **If `drift` is red**, upstream changed the declaration of a function cl-gbdt imports --
   or `tools/check-upstream.lisp` could not look at all. Its own header lists a fetch
   failure, a tag that does not exist upstream among them, as another cause of the same
   FAIL; this is reachable whenever PyPI reports a version whose `v`-prefixed GitHub tag is
   absent or spelled differently. **Read the job's output** before concluding a declaration
   changed. `ffi-spec/ABI-BLACKLIST.md` names this tool as its own maintenance path: a
   function reported ABSENT moves from that file's "still present" table to "moot", and one
   reported CHANGED is added to "still present".
4. **If `try` is red**, read *which* tests failed before concluding anything.
   On XGBoost, `xgboost-api-open-backend-against-vendored-library-warns-nothing` fails on
   every new release by construction: it asserts `open-backend` emits no
   `untested-backend-version` warning, and `src/version.lisp`'s `*xgboost-version-range*`
   names the pinned version as its `inferred-high`. **That test failing alone means the
   recorded range has not been widened yet**, which the bump does. LightGBM's C API
   exposes no version, so its legs never reach this path.
   Any *other* failing test is a real behavioural difference, and it belongs in
   `src/version.lisp`'s recorded range and in
   [Backend differences](docs/user-guide/backend-differences.md), the way XGBoost 1.7.0's
   `rank:pairwise` failure already is.
5. **If `discover` is red**, the detector could not look — PyPI was unreachable, or reported
   a version in a shape the script refuses to guess at. Nothing about upstream has been
   established either way.

To run the detection half by hand, without waiting for a schedule:

```bash
./tools/latest-upstream.sh
```

Once the workflow is on `master`, a whole run can also be triggered on demand with
`gh workflow run upstream.yml`.

## Regenerating the bindings

`src/lightgbm/c-api.lisp` and `src/xgboost/c-api.lisp` are generated, checked in,
and architecture-independent by construction (design doc section 5.1). **You do
not need to regenerate them to use, build, or test this library** -- the normal
build reads them as ordinary `cl-source-file`s and depends on nothing but `cffi`.
Regeneration is a developer-only step, for when a header is updated or the
emitter itself changes.

Regeneration needs Docker (to run c2ffi in a pinned, reproducible LLVM 18
environment) and, for the header-fetch step, network access. Run these in order
from the repository root:

```bash
tools/fetch-headers.sh
docker build -f tools/Dockerfile.c2ffi -t cl-gbdt-c2ffi:llvm-18 tools/
ros run -- --non-interactive --load tools/regen.lisp
```

1. `tools/fetch-headers.sh` downloads the headers reachable from each backend's
   `c_api.h`, at the tags `ffi-spec/VERSIONS` pins -- its `LIGHTGBM_TAG`/`XGBOOST_TAG`
   defaults read that file, so they cannot drift from it -- into `ffi-spec/`, then
   rewrites `ffi-spec/VERSIONS` to match what it fetched. An environment override both
   selects the tag to fetch and becomes the new pin, once the file is rewritten to
   match it: that is how a version bump is performed. No patching or hand-editing.
2. The `docker build` compiles c2ffi, pinned to an exact commit on its LLVM-18
   branch, into the `cl-gbdt-c2ffi:llvm-18` image. `tools/c2ffi.sh` invokes that
   image; `tools/regen.lisp` invokes `tools/c2ffi.sh`.
3. `tools/regen.lisp` runs c2ffi over the vendored headers for the local
   architecture, then runs `cl-gbdt/src/regen/all:emit-bindings` over its output, and
   validates the result (minimum function count, required symbols present, no
   architecture-dependent types) before replacing the committed file. A failed
   validation leaves the previously committed file untouched.

**`tools/regen.lisp` always rewrites both backends' `.spec` files, even when only one
header changed.** c2ffi's own output is not byte-stable across separate runs -- its
internal `ns`/`id` numbers on anonymous structs and macro-derived `const` entries can
shift, and entries can reorder, with no effect on the emitted `src/*/c-api.lisp` when
nothing in that backend's header actually changed. A regeneration aimed at one backend
should therefore `git checkout <base-commit> -- <the other backend's .spec path>` before
committing, so the diff reflects only the backend that changed, then re-run
`cl-gbdt/tests`'s `committed-bindings-match-their-committed-spec` to confirm the reverted
spec still reproduces the committed bindings for both backends. Separately,
`tools/fetch-headers.sh` `rm -rf`s each backend's whole `include/` directory before
repopulating just the headers, so both committed `.spec` files transiently show as
deleted in `git status` between the fetch and the following `regen.lisp` run -- expected,
and resolved once regeneration recreates them.

Expected output ends with two lines like:

```
==> LIGHTGBM
    99 functions, 12 constants -> src/lightgbm/c-api.lisp
==> XGBOOST
    78 functions, 0 constants -> src/xgboost/c-api.lisp
done
```

c2ffi generates for the local architecture only; design doc section 5.2 explains
why cross-architecture generation was tried and abandoned (it fails, and fails
silently -- see section 5.3 for how the emitter defends against that). The
architecture independence of the *output* does not depend on which architecture
generated it (section 5.1), so any one machine's regeneration is sufficient for
everyone.

`ffi-spec/ABI-BLACKLIST.md` records which C functions cl-gbdt must never call, and
why, independent of whether they happen to be emitted.

Every one of those 177 emitted functions is classified in
`ffi-spec/BINDING-COVERAGE.md` as `wrapped`, `planned`, or `excluded`;
`tools/ci/check-binding-coverage.lisp` fails the build on one that is none of the
three.

## Regenerating the API reference

`docs/API-REFERENCE.md` is generated, checked in, and covers every symbol `cl-gbdt`,
`cl-gbdt/lightgbm` and `cl-gbdt/xgboost` export, one section per symbol built from its
own docstring (and, for a class or condition, its slots' docstrings too). **You do not
need to regenerate it to use, build, or test this library** -- the same rule
`src/*/c-api.lisp` carries applies here: it is a developer-only step, for when a
docstring changes.

Unlike the bindings above, regeneration needs no Docker and no network access -- it
introspects a loaded image, not a C header. Run it from the repository root:

```bash
ros run -- --non-interactive --load tools/gen-api-reference.lisp
```

`tools/gen-api-reference.lisp` loads both backends' `/unified` systems (so all three
public packages are present to introspect) and the development-only `cl-gbdt/docgen`
system (`src/docgen/`), then writes `docs/API-REFERENCE.md` from what it finds. Neither
shared library is opened -- that happens only on an explicit `open-backend` call, and
nothing here makes one.

`tools/ci/check-api-reference.lisp` regenerates into a temporary file and fails the
build the same way `tests/bindings.lisp` does for the C bindings: byte-for-byte against
the committed copy, naming the first differing line and byte offset on a mismatch. It
also checks two floors a byte-for-byte comparison cannot: that every published symbol
carries a docstring (or points at a documented type, for a reader with none of its
own) and every class/condition slot a published reader exposes carries its own
`:documentation`, and that each of the three packages still publishes at least its
recorded symbol count -- catching an export dropped and honestly regenerated, which
byte-for-byte agreement alone would miss.
