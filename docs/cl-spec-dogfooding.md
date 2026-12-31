# cl-spec dogfooding log

## What this is

`cl-gbdt/specs` registers the project's Function Specs and Properties with
`cl-spec/definitions`. The Rove suite `cl-gbdt/tests/specs` checks each one at seed 42.
Both systems are optional. To run the suite from the shell:

```bash
./tools/fetch-cl-spec.sh
CL_GBDT_TEST_SYSTEM=cl-gbdt/tests/specs ros run -- --non-interactive \
  --load tools/ci/run-tests.lisp
```

In cl-mcp, load `cl-gbdt/specs/check-it` and use `spec-check-batch symbol=<target>`
to run a function's contract and its directly registered Properties.
[Contributor examples](../CONTRIBUTING.md#running-the-executable-specifications)

## 2026-11-30 contract coverage

`objective-parameters` now has a Function Spec for complete and incomplete plists. A
Property of `objective-single-float` checks the type recorded in the error for a non-real
element. Parameter generation exercises mixed-case string keys, metric lists, infinities
and NaNs. The history contract captures the input before the call so an implementation
that mutates a metric, a value or a dataset name cannot change the expected report too.
These state-observing contracts can be rerun using an integer seed and fresh inputs.
All seven Function Specs and ten Properties completed 200 trials at both seeds `42` and
`9287`. Every declared case ran, and no Function Spec rejected a generated input.

Both seeds `42` and `9287` caught an implementation of `contrib-shape` that accepted a
negative exact multiple. At seed `42`, the history checks also caught an implementation
that discarded every series only when `:early-stopped-p` was true. Both had passed the
earlier generated checks.

## 2026-11-29 compatibility check

The CI fetch script pins [cl-spec `2703216`](https://github.com/masatoi/cl-spec/commit/27032164088e53a9d13f37bd208425b77bd4f1f5).
The development prompts were synchronized with [cl-mcp `ade6d44`](https://github.com/cl-ai-project/cl-mcp/commit/ade6d4463ef36329cc4d35ab07cb121f46b3503d).
The six contracts and nine Properties each passed 200 trials at seed 42. The contracts
rejected zero inputs. The initial case counts were 99/101 for `contrib-shape`, 94/106 for
`normalize-parameters`, and 118/82 for `objective-single-float`, in declaration order.
After its generator added exact values and midpoint examples, `objective-single-float`
passed 122 `:real` and 78 `:not-real` calls at the same seed.
The generated runs reported `input-coverage-unmeasured`. The Property checks also reported
`rejection-counts-unmeasured`. For `normalize-parameters` and `training-report-from-history`,
the function-only calls also reported `properties-not-run` and the Properties-only calls
reported `contract-not-run`. The explicit batch selected all six contracts and nine Properties.

`series-values` now declares its elements as `(nullable double-float)`. The check-it backend
can sample the simple-vector spec directly. The domain still admits NIL and doubles and
excludes single-floats and adjustable vectors. The three contracts that depend on it
acquired new digests. Both columns use the current pin's `fnv1a64-v2:` algorithm.

| Function Spec | Before the declaration edit | After |
|---|---|---|
| `make-training-series` | `98d44f7c438f8270` | `f77f0f6b8018b32d` |
| `make-training-report` | `1f844c5f8cca1448` | `a395e55d46119375` |
| `training-report-from-history` | `fae4d8fbc0953a6e` | `ece59d8d43af9b53` |

The current backend generates `double-float` and `keyword` directly. The bundle keeps its
custom draws for decimal exponent coverage, repeated backend keys and true ratios. Plain
`ratio` still signals `generator-unavailable`. Whole-call generators can now supply an
explicit `:shrink` clause. The six generators in this bundle supply no shrinker. The pinned
backend also validates independently generated Property arguments before calling the body.
All nine Properties passed that validation.

The subsequent fix for [issue #48](https://github.com/masatoi/cl-gbdt/issues/48) widened
the objective conversion contract to every real. It now checks finite rounding, signed
overflow and infinity, NaNs, and the condition for a non-real element as four separate cases.

## September 2026 baseline

The rest of this log records the original measurements with cl-spec
[`08d3ada`](https://github.com/masatoi/cl-spec/commit/08d3adaf912b614537ca32cf5a9451fe0b807337),
including the generator limitations and mutation experiments at that revision.
**Every number below was re-measured on 2026-09-23** against the tree at `5f5535d`, in a fresh
cl-mcp worker, after `load-system cl-gbdt clear_fasls=true` and `load-system
cl-gbdt/specs/check-it`, with the local cl-spec checkout at that revision. Where
a number from planning did not reproduce, the entry says so and gives the re-measured one.
Two later changes moved the declarations, and every digest, case count and mutation result
below was re-measured the same way after each: the `*print-case*` fix (see [Findings about
cl-gbdt](#findings-about-cl-gbdt)), which widened `parameter-value` to hold symbols, and the
declared-domain fixes from PR review (G8).

## What was specified

Six Function Specs, each run with `spec-check function=... trials=200 seed="42"`, and nine
Properties, each run with `spec-check property=... profile=normal seed="42"`. Every row
passed; every contract rejected 0 generated inputs -- five have a `:pre`, which their
generators satisfy by construction (G5, G8) -- and every `:cases` contract
called every case. `rejected` is not measured for a Property -- each call reported
`rejection-counts-unmeasured` and `input-coverage-unmeasured` among its `verification_gaps`,
and each contract call reported `input-coverage-unmeasured`.

| Definition | Kind | Clauses used | Seed 42 result | Digest (`fnv1a64-v1:`) |
|---|---|---|---|---|
| `contrib-shape` | Function Spec | `:cases`, `:post`, `:args-generator` | 200/200, 0 rejected; `:derivable` 99, `:underivable` 101 | `7f7908d25e6aed16` |
| `normalize-parameters` | Function Spec | `:cases`, `:signals`, `:pre`, `:post`, `:args-generator` | 200/200, 0 rejected; `:even-length` 94, `:odd-length` 106 | `d7984447fe5a4857` |
| `objective-single-float` | Function Spec | `:cases`, `:signals`, `:pre`, `:post`, `:args-generator` | 200/200, 0 rejected; `:real` 118, `:not-real` 82 | `c9600e0e50ce2586` |
| `make-training-series` | Function Spec | `object-of` return, `:pre`, `:post`, `:args-generator` | 200/200, 0 rejected | `c252684cbca14d97` |
| `make-training-report` | Function Spec | `object-of` return, `:pre`, `:post`, `:args-generator` | 200/200, 0 rejected | `398fcb500e76da74` |
| `training-report-from-history` | Function Spec | `object-of` return, `:pre`, `:post`, `:args-generator` | 200/200, 0 rejected | `48d3d4dd3f1c4407` |
| `normalize-parameters-keeps-order-and-renames-keys` | Property (invariant) | built-in generation | 200/200 | `135e009326f8af30` |
| `normalize-parameters-values-denote-themselves` | Property (round-trip) | built-in generation | 200/200 | `78b7f86b8c06a213` |
| `normalize-parameters-ignores-the-caller-s-printer` | Property (invariant) | built-in generation | 200/200 | `546a8bbaae8f233b` |
| `objective-parameters-ends-with-the-one-canonical-objective` | Property (invariant) | built-in generation | 200/200 | `1f3c8eab3ebaaee7` |
| `objective-parameters-keeps-every-other-entry-in-order` | Property (invariant) | built-in generation | 200/200 | `85f21d3d2c4caadc` |
| `objective-parameters-is-idempotent` | Property (idempotence) | built-in generation | 200/200 | `678dda584e43793b` |
| `history-yields-one-series-per-pair-in-first-appearance-order` | Property (invariant) | built-in generation | 200/200 | `e3577e4ab65cf2c2` |
| `history-series-values-are-the-pair-s-values-in-order` | Property (invariant) | built-in generation | 200/200 | `9748758e7d1d35c3` |
| `history-series-name-is-the-dataset-s-name` | Property (invariant) | built-in generation | 200/200 | `e31e4d1de13d265a` |

"Built-in generation" means the arguments are drawn from their declared specs; several of
those specs have custom-generator children from `specs/values.lisp` (see G1). A digest covers
the declaration and its registered dependencies, not the function body under test.

The contracts' `result-data` at seed 42 also records a `:capabilities` plist. All six
contracts now draw their calls from an `:args-generator` and report `:shrinking :none`; the
nine Properties, whose arguments come from specs, report `:shrinking :available` (see G2 and
G8 for why the contracts moved).

## Why cl-spec rather than Rove, and what stayed Rove

The rule used, from the plan's section 15: one concrete value, or a past regression, stays a
Rove example; an invariant over a whole input set becomes a Property; a function's pre/post
conditions and signals become a Function Spec; and a regression that broke a general rule
stays in Rove *and* gets that rule written here.

- **`tests/parameters.lisp`** pins `0.05d0` → `"0.05"`, `0.05` (single) → `"0.05"`,
  `1.0d-7` with an `e` marker, `1/3` as a decimal, `T`/`NIL` as `"true"`/`"false"`, an odd
  plist refused, and `*print-base*` 16 not leaking. The three `normalize-parameters`
  Properties state the rules those examples were chosen to illustrate -- names and order;
  every value reads back as itself with no Lisp-only syntax; independence from
  `*print-base*`, `*print-radix*`, `*read-default-float-format*` and `*print-case*` -- over
  generated plists mixing integers, strings, booleans, symbols, single-floats, doubles and
  ratios. The contract adds the
  even/odd split with the `data-error` refusal.
- **`tests/prediction-shape.lisp`** pins a multiclass split, a single-class model, an inexact
  division, the zero-class exact division, and degenerate counts. The `contrib-shape`
  contract states the docstring's condition -- the shape exists exactly when the counts admit
  one, and then accounts for every element -- over generated counts.
- **`tests/objective.lisp`** pins every real type `objective-single-float` coerces and the
  non-reals it refuses, and lists LightGBM's objective aliases and eight near misses by hand.
  The contract states the coercion within one single-float rounding for any real within
  single-float range, subnormals included, and the refusal for any non-real; the three
  `objective-parameters` Properties state "exactly one objective survives", "every other
  entry survives in order, near misses included" and idempotence, over generated mixtures of
  aliases (keyword and string spellings, mixed case) and near misses.
- **`tests/training-history.lisp`** pins one series per pair, first-appearance order, values
  in iteration order, a NIL kept in its slot, and the empty cases. The three `history-*`
  Properties state the same four promises over generated histories that need not look like a
  real backend's -- a pair missing from an iteration, or repeated within one -- which is the
  wider domain the implementation's hash-table fold actually guarantees.
- **`tests/training-report.lisp`** pins that each reader returns its initarg, an unnamed
  series, NIL values, the early-stopping slots and `print-object`. The two constructor
  contracts state "reports back the same contents it was built from" (by `equal`/`equalp`, not
  `eq`: the API promises contents, not that the object keeps the caller's very string or
  vector) for generated arguments, with the result validated by `object-of`.

**No Rove test was removed or edited.** Each pins either a measured value (`0.05d0`,
`1.0d-7`, the alias list measured against LightGBM 4.7.0) or a regression that once
happened, and a generated Property that happens to cover the same input is not a guarantee
that it will keep drawing it. `check-objective-result`, the error-message wording tests, and
`print-object` output have no Property: each is one concrete fact.

## CLOS observations

**`object-of` was sufficient as a return contract.** `training-series-object` and
`training-report-object` describe an instance by its readers, with no MOP and no
construction, and three contracts use them as `:returns`. A failure names the path through
the readers. In Task 4, `(cl-spec:explain-data 'training-report-object ...)` on a report whose
one series held `#(1)` reported the error path `(training-report-series 0
training-series-values 0)`, the failing conjunct `(:vector-of (:satisfies double-or-nil-p))`
and the actual value `1` -- nested three objects deep, and precise enough to act on.

**`object-of` was insufficient as an input without a named generator.** It generates
nothing by itself, so `training-series-object` carries `(:generator
training-series-generator)`, which builds a series through `make-training-series`, so that
`(list-of training-series-object)` -- `make-training-report`'s declared `:series` domain --
is generable at all (that contract draws its calls from a whole-call generator instead, per
G5). That was a one-line workaround here because both classes have a public constructor
whose arguments are plain values. It would not be for `dataset` or `booster`,
which own foreign resources (deliberately out of scope, below).

## Gaps met

Each entry uses the section 17 fields. **Blocked** means it forced a workaround in this
bundle; **would be nice** means the bundle got by without one. **Recurred** means it came up
in more than one independent contract -- the plan's rule is to propose a cl-spec change only
for a gap that recurs, so an improvement line is given for those alone, kept to one line.

### G1 -- floats, ratios and keywords validate but do not generate

- **Status:** blocked. **Recurred:** yes -- `normalize-parameters` (values), the
  `objective-single-float` contract (`element-value`), the history specs
  (`history-entry`'s value, `best-score`) and the report constructors (`best-score`).
- **Target:** every definition whose domain holds a `double-float` or a ratio.
- **Wanted:** `(range double-float -1d3 1d3)`, `double-float`, `ratio` as generable specs.
- **Result (re-measured with `cl-spec:sample`):** `(range double-float 0 1)` is refused with
  `invalid-spec-form` ("RANGE is numeric; its base type must be INTEGER or REAL");
  `double-float`, `ratio` and `keyword` signal `generator-unavailable` ("no generator is
  registered for the type ..."); `real` and `(range real -1 1)` generate, but five draws at
  seed 42 were five `single-float`s.
- **Fallback:** custom generators in `specs/values.lisp` -- `finite-double-generator` (a
  signed integer mantissa scaled by 10^-8..10^8) and `non-integer-ratio-generator` -- each
  wrapped in a named spec (`finite-double`, `non-integer-ratio`); keywords are enumerated
  with `member`.
- **Pain:** moderate to write, and a lasting cost: **a custom value generator does not
  shrink**. Nor, per cl-spec's own README, does a built-in real: in the `objective-parameters`
  mutation (section 7) the counterexample shrank from six pairs to one and its key from
  `:applications` to `:apps`, but its value, the `(range real ...)` single-float `-271.05573`,
  came through exactly as drawn. Before the `*print-case*` fix widened `parameter-value`, the
  same run kept a `finite-double` (`-8.15221d8`) as drawn instead -- so neither the custom nor
  the built-in route to a non-integer number gives a counterexample whose numbers shrink.
- **Also:** `finite-double` excludes the ±infinity a real `best-score` can hold (the custom
  evaluation path records an overflowing value as a signed infinity), so the `best-score`
  domain in both constructors and `training-report-from-history` is narrower than the
  function's; the return spec says `(nullable real)`, which admits infinity. No infinity
  generator was written.
- **Proposed improvement:** built-in, shrinking generators for `double-float`, `ratio`,
  `keyword` and `(range double-float ...)`.

### G2 -- a whole-call generator turns shrinking off

- **Status:** blocked (accepted, not worked around). **Recurred:** yes -- every contract.
  First the four that needed correlated arguments (`contrib-shape`, `normalize-parameters`,
  `make-training-series`, `make-training-report`); then, once each contract declared its
  documented domain rather than a sampling one (G8), `objective-single-float` and
  `training-report-from-history` too. All six report `:capabilities (... :shrinking :none)`
  at seed 42. Declaring the true domain and keeping shrinking cannot both be had today: the
  true domain (`t`, unbounded integers) has no useful generator of its own.
- **Target:** any contract whose arguments must be drawn together.
- **Wanted:** a counterexample from a generated call shrunk the way a spec-drawn one is.
- **Result:** re-measured with a zero-class-accepting mutant of `contrib-shape` checked
  against the bundle's own `contrib-shape-arguments` generator: `:failed` on trial 1 with
  `(element-count 0 num-rows 25 num-features 12)`, `:shrunk-counterexample nil`,
  `:shrunk-outcome :none`, `:shrink-report (:candidates 0 :budget 100 :termination
  :no-shrinker)`. The same mutant under independently generated arguments shrank to
  `(element-count 0 num-rows 1 num-features 0)` (`:shrunk-outcome :used`).
- **Fallback:** none; the counterexample is read as drawn.
- **Pain:** low for these three-integer calls, higher for a report with nested series.
- **Proposed improvement:** let an `:args-generator` return a value per declared argument so
  each can be shrunk by its own spec.

### G3 -- independent generation misses the interesting case; the case report showed it

- **Status:** not a cl-spec defect as such. Recorded as what `:case-report` did well, plus
  one remaining risk.
- **Target:** `contrib-shape`.
- **Wanted:** both branches exercised, and the zero-class boundary (ELEMENT-COUNT 0 with
  positive rows) drawn, which the docstring singles out.
- **Result (re-measured, a scratch contract identical to the bundle's but without
  `:args-generator`):** at 200 trials, seed 42, the case report read `:derivable 3`,
  `:underivable 197` -- visible at once, where a bare `:passed` would have hidden it. At 1000
  trials the boundary was drawn once at seed 42, once at seeds 2 and 4, and not at all at
  seeds 1 and 3. A mutant that accepts a zero-class shape **passed at the CI budget of 200
  trials** at seed 42 and was caught only at trial 280 of 1000. Planning had recorded the
  boundary as "not drawn in 1000 trials"; at seed 42 that does not reproduce, though at two
  of five seeds it does. The bundle's biased generator (half constructed shapes, a quarter at
  ELEMENT-COUNT 0) catches the same mutant on trial 1 and calls the cases 99/101.
- **Fallback:** `:args-generator` -- which is what costs shrinking (G2).
- **Pain:** the right generator took one iteration once the case report was read.
- **Remaining risk:** the zero-class boundary is *inside* the `:underivable` case. A case
  report counts cases, not boundaries within one, so nothing would have flagged it had the
  case split been drawn differently. `tests/prediction-shape.lisp` still pins it as an
  example.

### G4 -- an `and` of a type and a `satisfies` validates but does not generate

- **Status:** blocked (worked around). **Recurred:** no -- `series-values` only.
- **Target:** the `values` slot of a training series.
- **Wanted:** one spec, the slot's documented type: `(and (type simple-vector) (vector-of
  (satisfies double-or-nil-p)))`.
- **Result (re-measured):** `cl-spec:sample` on `series-values` signals
  `generator-unavailable` ("no conjunct has an ordinary generator strategy").
- **Fallback, first:** a second spec for the same domain, `series-values-input` = `(vector-of
  (nullable finite-double) :max-length 6)`, generable because `vector-of` happens to produce
  simple-vectors. It was also wider than the slot -- it admitted an adjustable vector -- and
  bounded by a sampling limit (G8).
- **Fallback, now:** none needed. Once the constructor's contract drew its calls from a
  whole-call generator, `series-values` itself became the argument's declared domain, with
  `draw-values` producing the values; the second spec was deleted.
- **Pain:** the first fallback's -- two names for one concept -- was exactly where the
  declared domain drifted from the documented one.

### G5 -- all-`&key` targets: generated calls omit keys

- **Status:** blocked (worked around). **Recurred:** yes -- both constructors,
  `make-training-series` and `make-training-report`.
- **Target:** the two report constructors, which take only keyword arguments.
- **Wanted:** "every key the constructor needs is supplied" stated once, with the keys
  generated from their declared specs.
- **Result (re-measured, scratch contracts with the bundle's `:args` and no
  `:args-generator`):** a generated keyword call may omit any key. With `:pre (and index
  metric values)`, `make-training-series` refused **175 of 200** generated calls at seed 42.
  With `:pre (and series-p num-rounds-p)` over supplied-p variables, `make-training-report`
  refused **150 of 200** (planning had recorded 146 under a `:pre` that was not kept; 150 is
  this re-run's number, for the `:pre` just stated). A demand on one key alone, `:pre
  num-rounds`, still refused 104.
- **Fallback:** the supplied-p variables and the `:pre` stay in each contract -- they are what
  the contract *admits* -- and a whole-call `:args-generator` for each constructor supplies
  those keys, so 0 generated calls are refused, at the cost of G2. The first version of the
  bundle dropped the `:pre` along with the rejections, which left the contracts admitting
  `(make-training-series)`; see G8.
- **Also:** both generators, like `normalize-parameters-arguments`, draw a narrower domain
  than their declared `:args` (`best-score` 0..999 as whole doubles, at most three series;
  `normalize-parameters` five keys and integer values 0..999). The declared `:args` still
  validate; the value-type breadth for `normalize-parameters` lives in its Properties, which
  draw from `parameter-value`.
- **Proposed improvement:** a way to mark a keyword argument as always supplied during
  generation.

### G6 -- a generator body cannot draw from a registered spec

- **Status:** worked around. **Recurred:** yes, once G8 moved every contract onto a
  whole-call generator -- `draw-values`, the constructors' and the history contract's
  generators, and `objective-single-float-arguments` all need a double.
- **Target:** `training-series-generator` and the constructor generators, which need a
  vector of doubles and NILs.
- **Wanted:** draw from `finite-double` inside a `defgenerator`.
- **Result:** a `defgenerator` body is plain Lisp. `cl-spec:sample` exists, but its docstring
  describes it as "intended for inspecting what a spec admits, from the REPL or from an
  agent", with its own `:seed`, not as a composition call tied to the running generator.
- **Fallback:** the drawing is a plain function, `draw-finite-double` in
  `specs/values.lisp`, which `finite-double-generator` and every whole-call generator call
  alike (`draw-values`, `draw-metric`, `draw-name` likewise). An earlier version duplicated
  the scaling scheme in `draw-values` instead.
- **Pain:** low once shared; the cost is that a spec and its generator can be kept in step
  only by hand.

### G7 -- re-registration versus editability

- **Status:** a tension, not a blocker. **Recurred:** not applicable.
- **Target:** the bundle's layout.
- **Wanted:** both a function that re-registers every definition (cl-spec's own bundle wraps
  its definitions in a `register-specifications` function) and definitions a structural editor
  can address by name.
- **Result:** a `defspec-function` inside a `defun` is invisible to `lisp-edit-form`, which
  addresses top-level forms by `form_type` and `form_name`. Top-level was chosen, and
  `cl-gbdt/specs/all:register-specifications` re-`load`s each specification file from source
  into `cl-spec:*registry*` as bound -- `tests/specs/checks.lisp`'s
  `register-specifications-fills-a-fresh-registry` holds it to that against an empty registry.
  The first version documented `(asdf:load-system "cl-gbdt/specs" :force t)` instead. Measured
  in a fresh `ros run` image after `cl-spec:clear-registry`, that did bring back all 6 contracts
  and 9 Properties -- but by reloading cl-spec itself too (621 redefinitions), and it did so
  equally with `:force` given a list of the specification systems, and with no `:force` at all.
  Whether a load re-evaluates a dependency is up to the ASDF plan, not something ASDF promises
  for `:force t`, and in a long-lived worker redefining cl-spec's classes under live objects is
  worse than the stale registry it cures. So the documented route had to go either way.
- **Pain:** a reload replaces what it loads and leaves the rest, which is also why a long-lived
  worker can hold stale registrations -- Task 1's first
  `run-tests` failed on five leftover planning-session Function Specs until the worker was
  reset, and `tests/specs/checks.lisp`'s registry-completeness test is what caught it.

### G8 -- a whole-call generator hides a declared domain the target cannot take

- **Status:** a defect in this bundle's first version, found in PR review, and fixed. The
  cl-spec half is what made it invisible. **Recurred:** yes -- four contracts in two files.
- **Target:** `normalize-parameters`, both report constructors, `training-report-from-history`.
- **Wanted:** a contract's declared argument domain -- its `:args` specs and `:pre` -- to be
  one the target actually accepts, whatever the generator happens to draw.
- **Result:** four contracts admitted calls their targets cannot take, and every seed-42 run
  passed, because each run only saw what its generator drew. `cl-spec:check-call` against the
  first version's contracts:
  - `normalize-parameters` on `(42 7)`: the element spec `(or parameter-key parameter-value)`
    admits a number at a key position; `:error` (the target cannot name `42`).
  - `make-training-series` with no arguments, and `make-training-report` with none: every
    key is optional in an `&key` contract, and the omitted ones are NIL, which the slots do not
    admit; `:failed` on the return spec.
  - `make-training-series` with an adjustable `:values` vector: `(vector-of ...)` admits it,
    the constructor stores it as given, and the return spec's `simple-vector` refuses it;
    `:failed`.
  - `training-report-from-history` with an entry `#(0 "l2" 1d0)`: `tuple` admits a vector,
    and the target destructures a list.

  And one in the other direction, found while writing the regression test: `history-entry`
  named its metric `(member "l2" "auc" "binary_logloss")`, and `member` compares with EQL, so
  it admitted only those three string objects -- a freshly made `"l2"`, as any backend
  returns, was refused (`invalid-call-arguments`). It passed only because the generator
  handed back the very literals.
- **Fix, first pass:** a key-position `:pre` for `normalize-parameters`; supplied-p
  variables and `:pre` for the constructors' required keys (G5); `simple-vector` stated for
  the constructor's values; `(and (type list) (tuple ...))` for every tuple a helper
  destructures; a `metric-name` spec that validates any string and generates fresh ones from
  three names. `tests/specs/checks.lisp`'s `declared-domains-exclude-what-the-targets-cannot-take`
  pins each call above as refused or rejected.
- **Second pass, from the next review -- the narrow direction everywhere:** the first pass
  still let sampling limits stand in for the domain in most contracts, so documented calls
  were refused. `parameter-key` was a ten-keyword `member`, refusing `:feature-fraction` --
  the very backend-specific key the user guide's example passes, under an API with no
  per-key allowlist. `(range integer 0 50)` refused a 100-round report; `0..20` a series at
  index 100; `contrib-shape`'s `0..2000`, `-3..40` and `-2..20` any real-sized prediction;
  `:max-length 6` and `:max-length 9` longer histories and plists; `(nullable finite-double)`
  under a name that suggested finiteness. Each contract now declares the documented domain --
  `parameter-key` any keyword or string, unbounded integers, `(list-of t)` for the plist,
  `t` for the element `objective-single-float` refuses or coerces, `(nullable real)` for a
  best score -- and keeps its sampling in its generator. Against the first-pass contracts,
  `declared-domains-admit-what-the-targets-take` failed on all eight of its documented calls
  (`(:feature-fraction 1/3 ...)`, a string key, a list value, `(930000 10000 30)`, `1d-40`,
  index 100000, 100000 rounds with an infinite best score, nine datasets); it passes now.
  The same pass found `objective-single-float`'s rounding bound wrong at the small end: a
  relative bound fails for a subnormal result (`1d-40` becomes `9.999946e-41`), which the
  sampled magnitudes, all at least `1d-8`, had never reached.
- **Third pass, from the review after that:** one narrow domain was left. The docstring says
  `DATASET-NAMES` is "a sequence", read with `elt`, and the history contract declared
  `(list-of (nullable string))`; a vector of names -- which the function handles -- was
  refused. It is now `(or (list-of ...) (vector-of ...))`, and the admitted-calls test gained
  a vector case, which failed first. The same review caught an identity requirement left in a
  Property: `denotes-p` checked a passed-through string with `eq`, so an equivalent
  implementation returning a copy failed it; it now uses `string=` (checked against a mutant
  that copies every string value: `:passed`).
- **Pain:** nothing in a passing run points at this. cl-spec checks each generated call
  *against* `:args` -- `invalid-generated-arguments` catches a generator that strays outside
  -- but not the converse, and with `:args-generator` the declared domain is simply never
  sampled. The only probe was writing counterexample calls by hand for `check-call`.
- **Proposed improvement:** a way to sample a contract's declared domain independently of its
  `:args-generator` -- for instance, a check mode that also draws from the `:args` specs and
  reports admitted calls whose target signals or fails its return spec -- and a documentation
  note that `member` over strings validates by identity. Both directions were found only by
  review and hand-written `check-call`s; the rule the bundle now follows is written into
  `specs/values.lisp`'s header: a spec a Function Spec names states what the target accepts,
  and a generator only decides what is sampled.

## Findings about cl-gbdt

**`normalize-parameters` rendered a symbol value under the caller's `*print-case*`. Fixed on
this branch.** Before the fix:

```lisp
(normalize-parameters '(:boosting :gbdt))                        ; => (("boosting" . "GBDT"))
(let ((*print-case* :downcase)) (normalize-parameters '(:boosting :gbdt)))
                                                                 ; => (("boosting" . "gbdt"))
(with-standard-io-syntax (normalize-parameters '(:boosting :gbdt)))
                                                                 ; => (("boosting" . "GBDT"))
```

`parameter-value`'s docstring, which `normalize-parameters` calls for every value, said the
printer specials are bound locally "so the result cannot depend on bindings already in force
in the caller". That held for integers, floats, ratios, strings and booleans; a symbol fell
through to `princ-to-string` with only `*print-base*` and `*print-radix*` bound, so
`*print-case*` leaked. It was found while writing the printer Property: generating symbol
values and binding `*print-case*` made the Property fail at once.

The fix renders a symbol other than `T` and `NIL` as its `symbol-name` (`src/parameters.lisp`,
`parameter-value`), which is what the default printer produced, so a caller that never bound
`*print-case*` sees no change. It was made test-first:

- The Property's domain was widened first -- `parameter-value` in `specs/values.lisp` gained
  `(member :gbdt :dart :rf :binary :multiclass)`, `denotes-p` a symbol clause, and the printer
  Property a `*print-case*` argument. Against the unfixed implementation, at seed 42, it
  failed on trial 4 and shrank to `(pairs ((:learning-rate :gbdt)) base 2 radix t float-format
  double-float print-case :capitalize)`.
- A Rove regression test,
  `tests/parameters.lisp`'s `normalize-parameters-output-is-independent-of-the-caller-s-print-case`,
  failed under `:downcase` and `:capitalize`.
- After the fix both pass; the Property replays at seed 42 with the same digest
  (`292986cea7676c83`, `definition_match`, reproduction faithful) and passes 200/200.

**`objective-single-float` on a real beyond single-float range depends on the ambient
floating-point traps. Documented on this branch; the behaviour itself is open as
[issue #48](https://github.com/masatoi/cl-gbdt/issues/48).** Its docstring said it returns a
`single-float` for any real. For `1d100` it returns `single-float-positive-infinity` on this
aarch64 host, where SBCL enables no traps; where `:overflow` is trapped, as SBCL does by
default on x86-64, the same `coerce` signals `floating-point-overflow`. Inside `train` the call
runs under `with-foreign-float-traps-masked`, so there it is an infinity on every platform.
The contract admits reals within single-float range only (`within-single-range-p`, a `:pre`)
rather than pick one of the two, and `declared-domains-exclude-what-the-targets-cannot-take`
pins `1d100` as rejected. Review then pointed out that this left the source docstring ("any
real") and the contract ("in range") saying different things, which is the one thing a
contract read by an agent must not do. The docstring now states the same boundary: the
portable guarantee is within single-float range, and beyond it the outcome is the trap
state's, not the function's. Whether the function should give one answer there instead is
issue #48.

## Mutation evidence

A passing Property is only evidence if it can fail. Each of the three below replaces one
function for the duration of one call, runs one Property at seed 42 and the `:normal`
profile, and restores the original in `unwind-protect`. The snippets were written in the
plan's Task 2-4 briefs, which are git-ignored, so they are pasted here verbatim with this
re-run's output. The worker was killed afterwards, so nothing from these runs, or from the
scratch contracts behind G2, G3 and G5, outlived the session.

### `normalize-parameters` without its printer bindings

In package `cl-gbdt/specs/parameters`:

```lisp
(let ((original (fdefinition 'normalize-parameters)))
  (unwind-protect
       (progn
         (setf (fdefinition 'normalize-parameters)
               (lambda (plist)
                 (loop :for (key value) :on plist :by #'cddr
                       :collect (cons (substitute #\_ #\- (string-downcase (string key)))
                                      (princ-to-string value)))))
         (cl-spec:property-result-status
          (cl-spec:run-property 'normalize-parameters-ignores-the-caller-s-printer
                                :profile :normal :seed 42)))
    (setf (fdefinition 'normalize-parameters) original)))
;; => :FAILED
```

The same mutant and seed, reading the result's evidence: failed on trial 1 of 200;
counterexample `(pairs ((:objective 817/108) (:feature-fraction -2363/216) (:is-unbalance
nil) (:bagging-fraction "14zLJP2tcg6") (:learning-rate -4363/317) (:lambda-l1 24243)) base
29 radix nil float-format double-float print-case :capitalize)`, shrunk (`:used`) to `(pairs
((:lambda-l1 10)) base 2 radix t float-format single-float print-case :upcase)` -- an
integer printed in binary with a radix marker.

### `objective-parameters` matching aliases by prefix

In package `cl-gbdt/specs/objective`:

```lisp
(let ((original (fdefinition 'objective-parameters)))
  (unwind-protect
       (progn
         (setf (fdefinition 'objective-parameters)
               (lambda (parameters)
                 (append (loop :for (key value) :on parameters :by #'cddr
                               :unless (some (lambda (alias)
                                               (eql 0 (search alias
                                                              (substitute
                                                               #\_ #\-
                                                               (string-downcase
                                                                (string key))))))
                                             *objective-aliases*)
                                 :append (list key value))
                         (list :objective "none"))))
         (let ((result (cl-spec:run-property
                        'objective-parameters-keeps-every-other-entry-in-order
                        :profile :normal :seed 42)))
           (list (cl-spec:property-result-status result)
                 (cl-spec:trial-observation-arguments
                  (cl-spec:property-result-shrunk-evidence result)))))
    (setf (fdefinition 'objective-parameters) original)))
;; => (:FAILED (((:APPS -271.05573))))
```

Failed on trial 1; the original counterexample was `(pairs ((:loss 1484/73) (:objective-type
:dart) (:num-class 4459/139) (:losses "P2tcg6Y1z") ("App" 309/46) (:applications
-271.05573)))`. The shrinker reached the near miss `:apps` -- which the prefix match wrongly
drops as `app` -- and left the single-float value as drawn (G1).

### `training-report-from-history` dropping NIL values

In package `cl-gbdt/specs/history`:

```lisp
(let ((original (fdefinition 'training-report-from-history)))
  (unwind-protect
       (progn
         (setf (fdefinition 'training-report-from-history)
               (lambda (history num-rounds dataset-names &rest keys)
                 (let ((report (apply original history num-rounds dataset-names keys)))
                   (cl-gbdt/src/training-report:make-training-report
                    :num-rounds num-rounds
                    :series (mapcar (lambda (series)
                                      (cl-gbdt/src/training-report:make-training-series
                                       :index (training-series-index series)
                                       :name (training-series-name series)
                                       :metric (training-series-metric series)
                                       :values (remove nil (training-series-values series))))
                                    (training-report-series report))))))
         (let ((result (cl-spec:run-property
                        'history-series-values-are-the-pair-s-values-in-order
                        :profile :normal :seed 42)))
           (list (cl-spec:property-result-status result)
                 (cl-spec:trial-observation-arguments
                  (cl-spec:property-result-shrunk-evidence result)))))
    (setf (fdefinition 'training-report-from-history) original)))
;; => (:FAILED ((((0 "l2" NIL))) (NIL "RBdpN84rX" NIL NIL)))
```

Failed on trial 1, from a six-iteration history; HISTORY shrank (`:used`) to one iteration
holding one entry with a NIL value. DATASET-NAMES was left as drawn, since the Property makes
no claim about it.

## What was deliberately not done

Out of scope for this first pass, per the plan's section 18:

- **No change to cl-spec.** Every gap above is recorded, not fixed; the improvement lines are
  proposals only.
- **No generic-function DSL, no MOP-inferred slots or initargs, no generic-function
  instrumentation.** `defspec-function` calls a symbol's function, so a generic function
  could be checked through its dispatch, but none of the 13 unified generics was specified
  here.
- **No resource-lifecycle framework, and no generators for backends, datasets or boosters.**
  Those own foreign memory; nothing in the bundle opens a shared library, and
  `tools/ci/run-tests.lisp` fails `cl-gbdt/tests/specs` if one is opened.
- **No large functional property-based testing,** and no backend-comparing Property.
- **No existing Rove test removed.**
- **Phase 4 deferred:** CLOS objects as inputs -- `early-stopping-watcher` and its
  `observe-iteration` as a stateful contract (`:capture`, `:state-post`) -- is the next step,
  not this one.
