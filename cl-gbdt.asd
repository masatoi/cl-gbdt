(defsystem "cl-gbdt"
  :version "0.2.0"
  :author "Satoshi Imai <satoshi.imai@gmail.com>"
  :license "MIT"
  :description "Common Lisp wrapper exposing LightGBM and XGBoost through one API"
  :class :package-inferred-system
  :depends-on ("cl-gbdt/src/all")
  :in-order-to ((test-op (test-op "cl-gbdt/tests"))))

(defsystem "cl-gbdt/regen"
  :description "Binding emitter. Development only; never part of a build."
  :license "MIT"
  :class :package-inferred-system
  :depends-on ("cl-gbdt/src/regen/all"))

(defsystem "cl-gbdt/docgen"
  :description "API-reference emitter. Development only; never part of a build."
  :license "MIT"
  :class :package-inferred-system
  :depends-on ("cl-gbdt/src/docgen/all"))

;;; Layer 1 alone: the library's lifetime, the backend's CLOS types, and its own
;;; LightGBM-specific operations. Loading this does NOT define the `cl-gbdt' package -- the
;;; unified API's methods live in the `/unified' system defined just below.
(defsystem "cl-gbdt/lightgbm"
  :description "LightGBM backend, Layer 1 only: the library's lifetime and LightGBM's own
API. Load cl-gbdt/lightgbm/unified for cl-gbdt's 13 portable generic functions."
  :license "MIT"
  :class :package-inferred-system
  :depends-on ("cl-gbdt/src/lightgbm/all"))

(defsystem "cl-gbdt/lightgbm/unified"
  :description "LightGBM backend plus cl-gbdt's 13 unified-API methods, and core cl-gbdt
with them. This is what a caller of cl-gbdt:train loads."
  :license "MIT"
  :class :package-inferred-system
  :depends-on ("cl-gbdt/src/lightgbm/unified"))

;;; Layer 1 alone, exactly as `cl-gbdt/lightgbm' above; `cl-gbdt/xgboost/unified' is the
;;; system that adds the unified API's methods on top.
(defsystem "cl-gbdt/xgboost"
  :description "XGBoost backend, Layer 1 only: the library's lifetime, XGBoost's own API and
slice-model. Load cl-gbdt/xgboost/unified for cl-gbdt's 13 portable generic functions."
  :license "MIT"
  :class :package-inferred-system
  :depends-on ("cl-gbdt/src/xgboost/all"))

(defsystem "cl-gbdt/xgboost/unified"
  :description "XGBoost backend plus cl-gbdt's 13 unified-API methods, and core cl-gbdt
with them. This is what a caller of cl-gbdt:train loads."
  :license "MIT"
  :class :package-inferred-system
  :depends-on ("cl-gbdt/src/xgboost/unified"))

(defsystem "cl-gbdt/conformance"
  :description "Reusable checks of the portable API for backend implementers."
  :license "MIT"
  :depends-on ("cl-gbdt")
  :components ((:file "conformance/suite")))

(defsystem "cl-gbdt/tests/conformance"
  :description "Test the reusable conformance suite with a library-free adapter."
  :license "MIT"
  :class :package-inferred-system
  :depends-on ("rove" "cl-gbdt/tests/conformance/checks")
  :perform (test-op (op c)
             (unless (symbol-call :rove :run c)
               (error "Backend conformance suite tests failed."))))

(defsystem "cl-gbdt/tests"
  :author "Satoshi Imai <satoshi.imai@gmail.com>"
  :license "MIT"
  :description "Test system for cl-gbdt"
  :class :package-inferred-system
  ;; Hand-maintained: package-inferred-system does not scan tests/ on its own, so a
  ;; new tests/*.lisp file needs a matching entry added here by hand. Forget one and
  ;; rove happily runs one suite fewer, all green -- a green run of a suite that
  ;; simply never existed, not a red one. tests/bindings.lisp's
  ;; test-suite-depends-on-lists-every-test-file asserts this list stays complete.
  :depends-on ("cl-gbdt/tests/conditions"
               "cl-gbdt/tests/data"
               "cl-gbdt/tests/regen"
               "cl-gbdt/tests/bindings"
               "cl-gbdt/tests/backend"
               "cl-gbdt/tests/handle"
               "cl-gbdt/tests/handle-ownership"
               "cl-gbdt/tests/parameters"
               "cl-gbdt/tests/protocol"
               "cl-gbdt/tests/library"
               "cl-gbdt/tests/foreign"
               "cl-gbdt/tests/version"
               "cl-gbdt/tests/training-report"
               "cl-gbdt/tests/training-history"
               "cl-gbdt/tests/training-early-stopping"
               "cl-gbdt/tests/missing-value"
               "cl-gbdt/tests/categorical-features"
               "cl-gbdt/tests/feature-names"
               "cl-gbdt/tests/prediction-shape"
               "cl-gbdt/tests/objective"
               "cl-gbdt/tests/custom-metric"
               "cl-gbdt/tests/docgen"
               "cl-gbdt/tests/xgboost-file-input")
  :perform (test-op (op c) (symbol-call :rove :run c)))

;;; Named for its path, like every other system here. That is not only for consistency:
;;; rove discovers a package-inferred-system's tests by walking the dependencies whose
;;; names have the system's own name as a literal string prefix
;;; (`rove/core/suite/file.lisp', `system-component-p'). The former name,
;;; `cl-gbdt/functional-tests', is not a prefix of `cl-gbdt/tests/functional/lightgbm',
;;; so rove found nothing and reported "0 tests completed" -- a green run of an empty
;;; suite.
(defsystem "cl-gbdt/tests/functional"
  :description "Tests that call the real LightGBM and XGBoost shared libraries. SBCL
only: the round trips pin arrays with sb-sys directly, unlike src/data.lisp's #+sbcl
guard, and have no portable fallback."
  :license "MIT"
  :class :package-inferred-system
  :depends-on ("cl-gbdt/tests/functional/lightgbm"
               "cl-gbdt/tests/functional/lightgbm-api"
               "cl-gbdt/tests/functional/xgboost"
               "cl-gbdt/tests/functional/xgboost-api"
               "cl-gbdt/tests/functional/backend-conformance"
               ;; Backend-neutral: the same assertions against both backends, per policy
               ;; section 13's portable-contract split. See its own header for why it is
               ;; not part of either backend's file.
               "cl-gbdt/tests/functional/evaluation"
               ;; Backend-neutral too, and built on the file above: it imports that file's
               ;; *FIXTURES* rather than restating them. `train''s secondary value, the
               ;; training report -- policy section 9, Phase 3a.
               "cl-gbdt/tests/functional/training-report"
               ;; The same *FIXTURES* again, one phase further on: `train''s
               ;; :EARLY-STOPPING, which shortens the run itself rather than only
               ;; describing it -- policy section 9, Phase 3b.
               "cl-gbdt/tests/functional/early-stopping"
               ;; The same *FIXTURES* once more: `make-dataset' ingesting a
               ;; `cl-gbdt:csr-matrix' on both backends, and the `:sparse-input'
               ;; capability that gates it.
               "cl-gbdt/tests/functional/sparse-input"
               ;; The declaration that goes with the file above: `make-csr-matrix''s
               ;; :IMPLICIT-VALUE, what an absent entry means in the caller's own data, and
               ;; the per-backend refusal of a declaration that disagrees.
               "cl-gbdt/tests/functional/implicit-value"
               ;; And once more again: `make-dataset''s :MISSING, the value that means
               ;; missing, and the `:missing-value' capability that gates it -- true on
               ;; XGBoost, false on LightGBM, which signals instead.
               "cl-gbdt/tests/functional/missing-value"
               ;; The same *FIXTURES* once more: `make-dataset''s
               ;; :CATEGORICAL-FEATURES, which columns hold categories rather than
               ;; quantities, and the `:categorical-features' capability that gates it.
               "cl-gbdt/tests/functional/categorical-features"
               ;; The same *FIXTURES* one last time, and the only entry here about
               ;; `predict''s SECOND return value: the shape the backend reports for the
               ;; result it just wrote, and the `:prediction-shape' capability, which no
               ;; operation refuses on -- a false answer means a NIL second value rather
               ;; than a signal.
               "cl-gbdt/tests/functional/prediction-shape"
               ;; `with-backend', the third of the `with-*' lifetime macros. Functional
               ;; rather than layer 1 because `close-backend' is a `defun' and cannot be
               ;; specialised on a mock the way `free-dataset' is in tests/backend.lisp.
               "cl-gbdt/tests/functional/with-backend"
               ;; The only file here that starts threads. `sb-thread' directly -- this system
               ;; is already declared SBCL-only above. Its header says at length what a green
               ;; run does NOT establish; read that before citing it as evidence of thread
               ;; safety, which it is not.
               "cl-gbdt/tests/functional/threads"
               ;; Like `with-backend' and `threads' above, this entry does not build on
               ;; those *FIXTURES* either: a custom objective's claim is that it reproduces
               ;; a built-in one exactly, so it states a deterministic fixture of its own.
               ;; `train''s :OBJECTIVE, and the `:custom-objective' capability that gates it.
               "cl-gbdt/tests/functional/custom-objective"
               ;; Nor does this one, and for a related reason: `train''s :EVALUATION, and
               ;; the `:custom-evaluation' capability that gates it. A caller-written metric
               ;; claims to reproduce a library one exactly, so it too states a
               ;; deterministic fixture of its own -- with a validation block of a DIFFERENT
               ;; height from its training block, which is what makes a per-dataset read
               ;; distinguishable from a training-set read.
               "cl-gbdt/tests/functional/custom-evaluation"
               ;; The two entries here that declare NO unified-API dependency: each names its
               ;; own backend's public package -- `cl-gbdt/lightgbm', `cl-gbdt/xgboost' --
               ;; and nothing else of this project, no `cl-gbdt' and not even the shared
               ;; tests/functional/support.lisp, which reaches Layer 2 itself. That absence
               ;; IS the property under test -- Layer 1 trains and predicts with no unified
               ;; API in the image -- and `tools/ci/check-leaf-systems.lisp', which loads
               ;; every leaf system alone in a fresh subprocess, is what holds both files to
               ;; it. Adding an edge here or in either file's own package form would destroy
               ;; the test silently rather than fail it, so neither belongs.
               "cl-gbdt/tests/functional/lightgbm-standalone"
               "cl-gbdt/tests/functional/xgboost-standalone")
  :perform (test-op (op c) (symbol-call :rove :run c)))

;;; The following note records the September 2026 layout. The systems below now split
;;; registration (cl-spec/definitions) from execution (the public cl-spec/check-it system).

;;; The executable specifications under specs/: cl-spec contracts and Properties about
;;; cl-gbdt's pure helpers and report objects. Optional -- nothing above depends on it, and
;;; it is the only system here that names cl-spec. It needs cl-spec core only; the check-it
;;; generator backend comes in through `cl-gbdt/specs/check-it', an inferred system
;;; (specs/check-it.lisp), which is what running the checks needs.
(defsystem "cl-gbdt/specs"
  :description "Executable cl-spec specifications of cl-gbdt's pure helpers and report
objects. Registers declarations with cl-spec/definitions and opens no shared library."
  :license "MIT"
  :class :package-inferred-system
  :depends-on ("cl-gbdt/specs/all"))

(defsystem "cl-gbdt/specs/check-it"
  :description "Executable specifications with the check-it generator backend."
  :license "MIT"
  :depends-on ("cl-gbdt/specs" "cl-spec/check-it")
  :components ((:file "specs/check-it-package")))

;;; Runs every definition in `cl-gbdt/specs' at a fixed seed. Named under cl-gbdt/tests/ so
;;; rove's prefix match finds tests/specs/checks.lisp; kept out of `cl-gbdt/tests' itself so
;;; that the layer 1 suite never needs cl-spec.
(defsystem "cl-gbdt/tests/specs"
  :description "Rove suite running every cl-gbdt/specs contract and Property at a fixed
seed. Needs cl-spec and check-it; opens no shared library."
  :license "MIT"
  :class :package-inferred-system
  :depends-on ("cl-gbdt/tests/specs/checks")
  :perform (test-op (op c) (symbol-call :rove :run c)))
