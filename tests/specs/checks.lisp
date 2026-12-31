;;;; checks.lisp --- Run every executable specification at a fixed seed.
;;;;
;;;; The bundle in specs/ declares contracts and Properties; nothing runs them until something
;;;; asks. This file is that something for CI: every Function Spec `cl-gbdt/specs/all' lists is
;;;; checked with `cl-spec:check-function', and every Property with `cl-spec:run-property',
;;;; both at +SEED+, so a red run replays exactly.
;;;;
;;;; A pass here means "not falsified over the trials that were generated" -- not a proof. It
;;;; is also stricter than `status :passed': a contract that rejected any generated input, or
;;;; whose `:cases' left a case uncalled, fails too, because a pass that never reached a branch
;;;; says nothing about that branch.
;;;;
;;;; Needs no shared library: `tools/ci/run-tests.lisp' fails this system if one is opened.

(uiop:define-package #:cl-gbdt/tests/specs/checks
  (:use #:cl #:rove)
  ;; Bare: the bundle plus the check-it backend, which is what makes generation possible.
  (:import-from #:cl-gbdt/specs/check-it)
  (:import-from #:cl-spec)
  (:import-from #:cl-gbdt/specs/all
                #:contract-names
                #:property-names
                #:register-specifications))

(in-package #:cl-gbdt/tests/specs/checks)

(defparameter +seed+ 42
  "The seed every check here runs at. Fixed so that a failure in CI replays locally with
`spec-check' and the same seed.")

(defparameter +contract-trials+ 200
  "Trials per Function Spec. Properties take their count from their own `:normal' profile.")

(defparameter +property-trials+ 200
  "The `:normal' budget every Property in the bundle declares.")

(defun home-package-prefix-p (symbol prefix)
  "True when SYMBOL's home package name starts with PREFIX."
  (let ((package (symbol-package symbol)))
    (and package
         (let ((name (package-name package)))
           (and (>= (length name) (length prefix))
                (string= prefix name :end2 (length prefix)))))))

(deftest every-registered-definition-is-listed
  (testing "the registry holds nothing from this project that the lists leave out"
    ;; The lists are what the two tests below run. A definition added to specs/ and not to
    ;; them would load, register, and never be checked -- a green run of one check fewer.
    (let ((contracts (remove-if-not (lambda (name) (home-package-prefix-p name "CL-GBDT/"))
                                    (cl-spec:list-function-specs)))
          (properties (remove-if-not (lambda (name)
                                       (home-package-prefix-p name "CL-GBDT/SPECS/"))
                                     (cl-spec:list-properties))))
      (ok (null (set-difference contracts (contract-names)))
          (format nil "unlisted contracts: ~S" (set-difference contracts (contract-names))))
      (ok (null (set-difference properties (property-names)))
          (format nil "unlisted properties: ~S"
                  (set-difference properties (property-names))))
      (ok (null (set-difference (contract-names) contracts))
          (format nil "listed but unregistered contracts: ~S"
                  (set-difference (contract-names) contracts)))
      (ok (null (set-difference (property-names) properties))
          (format nil "listed but unregistered properties: ~S"
                  (set-difference (property-names) properties)))
      (ok (plusp (length (contract-names))) "the bundle lists at least one contract")
      (ok (plusp (length (property-names))) "the bundle lists at least one property"))))

(deftest every-contract-holds-at-the-fixed-seed
  (let ((policy '(:policy-version 1
                  :requirements ((:kind :requested-trials-completed)
                                 (:kind :all-declared-cases :min-checked 1)))))
    (dolist (name (contract-names))
      (testing (symbol-name name)
        (let* ((result (cl-spec:check-function name :trials +contract-trials+ :seed +seed+))
               (rejected (cl-spec:function-check-result-rejected result)))
          (ok (eq :passed (cl-spec:judge-contract-result result policy))
              (format nil "~A (seed ~D)"
                      (cl-spec:format-check-summary result :policy policy) +seed+))
          (ok (eql 0 rejected)
              (format nil "~S rejected ~S inputs at seed ~D" name rejected +seed+))))))
  (ok (some (lambda (name) (getf (cl-spec:function-spec-data name) :cases))
            (contract-names))
      "At least one contract declares cases."))

(deftest every-property-holds-at-the-fixed-seed
  (dolist (name (property-names))
    (testing (format nil "~S" name)
      (let ((result (cl-spec:run-property name :profile :normal :seed +seed+)))
        (ok (eq :passed (cl-spec:property-result-status result))
            (format nil "~S at seed ~D: ~S" name +seed+
                    (cl-spec:property-result-status result)))
        (ok (eql +property-trials+ (cl-spec:property-result-trials result))
            (format nil "~S ran ~S trials" name (cl-spec:property-result-trials result)))))))

(deftest printer-property-runs-with-a-truncated-repl-printer
  (let ((result
          (let ((*print-length* 1))
            (cl-spec:run-property
             'cl-gbdt/specs/parameters:normalize-parameters-ignores-the-caller-s-printer
             :profile :normal :seed +seed+))))
    (ok (eq :passed (cl-spec:property-result-status result)))
    (ok (= +property-trials+ (cl-spec:property-result-trials result)))))

(deftest series-values-can-be-sampled-directly
  (let* ((spec 'cl-gbdt/specs/training-report:series-values)
         (samples (cl-spec:sample spec :count 20 :seed +seed+)))
    (ok (= 20 (length samples)))
    (ok (every (lambda (sample) (cl-spec:validp spec sample)) samples))
    (ok (cl-spec:validp spec #(nil 1d0)))
    (ok (not (cl-spec:validp spec #(1f0))))
    (ok (not (cl-spec:validp spec (make-array 1 :adjustable t :initial-element nil))))))

(defun call-verdict (name arguments)
  "Check the one call NAME applied to ARGUMENTS against NAME's registered contract.

Return `:refused' when ARGUMENTS miss the contract's declared argument specs, and otherwise the
`check-call' status: `:rejected' when `:pre' refuses the call, else `:passed', `:failed' or
`:error' for what the target did with it."
  (handler-case (cl-spec:call-check-result-status (cl-spec:check-call name arguments))
    (cl-spec:invalid-call-arguments () :refused)))

(defun wrapped-verdict (target wrapper arguments)
  "Check a single call with a temporary implementation and always restore the target."
  (let ((tag (gensym)))
    (sb-int:encapsulate target tag wrapper)
    (unwind-protect (call-verdict target arguments)
      (sb-int:unencapsulate target tag))))

(deftest parameter-contract-rejects-destructive-normalization
  (let ((target 'cl-gbdt/src/parameters:normalize-parameters))
    (dolist (position '(0 1))
      (ok (eq :failed
              (wrapped-verdict target
                               (lambda (original plist)
                                 (nstring-downcase (nth position plist))
                                 (funcall original plist))
                               (list (list (copy-seq "Tree-Method") (copy-seq "Hist")))))))
    (ok (eq :failed
            (wrapped-verdict target
                             (lambda (original plist)
                               (nstring-upcase (first plist))
                               (funcall original plist))
                             (list (list (copy-seq "dangling"))))))))

(deftest generated-parameter-strings-are-fresh
  ;; Replaying a draw must yield distinct mutable strings, including nested metric names.
  (labels ((strings (value)
             (typecase value
               (string (list value))
               (cons (mapcan #'strings value))))
           (sample ()
             (let ((*random-state* (sb-ext:seed-random-state 42)))
               (loop :repeat 200
                     :append (strings (list (cl-gbdt/specs/values:draw-parameter-key)
                                            (cl-gbdt/specs/values:draw-parameter-value)))))))
    (let ((first (sample)) (second (sample)))
      (ok (equal first second))
      (ok (member "MAX-DEPTH" first :test #'string=))
      (ok (member "auc" first :test #'string=))
      (ok (member "binary:logistic" first :test #'string=))
      (ok (notany #'eq first second)))))

(deftest history-contract-rejects-destructive-metric-changes
  (ok (eq :failed
          (wrapped-verdict 'cl-gbdt/src/training/history:training-report-from-history
                           (lambda (original history rounds names)
                             (nstring-upcase (second (caar history)))
                             (funcall original history rounds names))
                           (list (list (list (list 0 (copy-seq "auc") 1d0))) 1 (list nil))))))

(deftest training-report-contract-allows-copying-the-series-list
  (let ((series (cl-gbdt/src/training-report:make-training-series
                 :index 0 :metric "auc" :values #(0.5d0))))
    (ok (eq :passed
            (wrapped-verdict 'cl-gbdt/src/training-report:make-training-report
                             (lambda (original &key series num-rounds)
                               (funcall original :series (copy-list series) :num-rounds num-rounds))
                             (list :series (list series) :num-rounds 1))))))

(deftest parameter-numbers-require-one-complete-decimal-token
  (dolist (example '((0.5d0 "0.5 0") (1/2 "0.5 ") (16d0 "#x10")
                     (1/2 "1/2") (0.5 "0.5f0") (1d0 "1e") (1d0 "1e99999")
                     (31 " 31") (0.5d0 "0.25")))
    (destructuring-bind (value text) example
      (ok (not (cl-gbdt/specs/parameters::denotes-p value text))
          (format nil "refuse ~S for ~S" text value))))
  (dolist (example '((1/2 "+.5") (0.5d0 "5E-1") (-31 "-31") (1d-7 "1.0e-7")))
    (ok (apply #'cl-gbdt/specs/parameters::denotes-p example)
        (format nil "accept ~S" example))))

(deftest decimal-token-checks-use-round-to-nearest
  (let ((saved (sb-int:get-floating-point-modes)))
    (unwind-protect
         (dolist (mode '(:zero :negative-infinity :positive-infinity))
           (sb-int:set-floating-point-modes :rounding-mode mode)
           (ok (cl-gbdt/specs/parameters::denotes-p 0.1d0 "0.1"))
           (ok (cl-gbdt/specs/parameters::denotes-p -0.1d0 "-0.1"))
           (ok (eq mode (getf (sb-int:get-floating-point-modes) :rounding-mode))))
      (apply #'sb-int:set-floating-point-modes saved))))

(deftest parameter-tokens-preserve-special-values-and-metric-lists
  (dolist (example (list (list sb-ext:double-float-positive-infinity "Infinity" "-Infinity")
                         (list sb-ext:single-float-negative-infinity "-Infinity" "Infinity")
                         (list (sb-kernel:make-double-float #x7ff80000 1) "NaN" "0.0")
                         (list -0d0 "-0.0" "0.0")
                         (list (/ -1 (ash 1 1200)) "-0.0" "0.0")
                         (list '(3 (:metric "auc")) "(3 (METRIC auc))" "(3 #)")
                         (list '(1 3 5) "(1 3 5)" "")
                         (list '(:rmse) "(RMSE)" "(AUC L2)")
                         (list '(:auc :l2 :rmse) "(AUC L2 RMSE)" "(AUC ...)")))
    (destructuring-bind (value valid invalid) example
      (ok (cl-gbdt/specs/parameters::denotes-p value valid))
      (ok (not (cl-gbdt/specs/parameters::denotes-p value invalid))))))

(defstruct (counted-parameter
            (:print-object (lambda (object stream)
                             (format stream "value-~D" (incf (counted-parameter-prints object))))))
  (prints 0))

(deftest parameter-contract-allows-objects-with-stateful-printers
  (dolist (wrap (list #'identity #'list))
    (let* ((object (make-counted-parameter))
           (value (funcall wrap object)))
      (ok (cl-gbdt/specs/parameters::denotes-p value "caller-defined spelling"))
      (ok (zerop (counted-parameter-prints object)))
      (ok (eq :passed (call-verdict 'cl-gbdt/src/parameters:normalize-parameters
                                    (list (list :option value))))))))

(deftest objective-rounding-at-representable-values-and-midpoints
  ;; The gap above 1 in binary32 is 2^-23. A quarter and three quarters of
  ;; that gap put the exact input on opposite sides of the midpoint.
  (dolist (example (list (list 1 1f0 0.99999994f0)
                         (list (+ 1 1/33554432) 1f0 1.0000001f0)
                         (list (+ 1 1/16777216) 1f0 1.0000001f0)
                         (list (+ 1 3/16777216) 1.0000002f0 1.0000001f0)
                         (list (+ 1 3/33554432) 1.0000001f0 1f0)
                         (list (- (+ 1 3/33554432)) -1.0000001f0 -1f0)
                         ;; These two inputs become the same double-float.
                         (list (- (+ 1 1/16777216) (expt 2 -100)) 1f0 1.0000001f0)
                         (list (+ 1 1/16777216 (expt 2 -100)) 1.0000001f0 1f0)
                         (list (* 3/4 (rational least-positive-single-float))
                               least-positive-single-float 0f0)
                         (list (* -1/4 (rational least-positive-single-float))
                               -0f0 (- least-positive-single-float))
                         (list least-positive-single-float least-positive-single-float 0f0)
                         (list -0d0 -0f0 0f0)
                         (list (- (expt 2 -151)) -0f0 0f0)
                         (list 0 0f0 -0f0)
                         (list 0 0f0 least-positive-single-float)))
    (destructuring-bind (input nearest neighbor) example
      (ok (eql nearest (cl-gbdt/src/config/objective:objective-single-float input)))
      (ok (cl-gbdt/specs/objective::within-single-rounding-p nearest input))
      (ok (not (cl-gbdt/specs/objective::within-single-rounding-p neighbor input))
          (format nil "~S must round to ~S, got ~S" input nearest neighbor)))))

(deftest ratio-parameter-domain-follows-the-double-float-range
  (let ((name 'cl-gbdt/src/parameters:normalize-parameters)
        (limit (rational most-positive-double-float))
        (large (/ (expt 10 309) 3)))
    (dolist (sign '(1 -1))
      (ok (eq :rejected (call-verdict name (list (list :rate (* sign large))))))
      (ok (eq :passed (call-verdict name (list (list :rate (* sign (- limit 1/2))))))))
    (ok (eq :passed (call-verdict name (list (list :count (expt 10 309))))))
    (ok (eq :passed (call-verdict name (list (list :rate large :dangling))))
        "an odd plist still signals data-error before rendering any value")))

(deftest incomplete-parameter-pairs-signal-before-key-conversion
  (dolist (target '(cl-gbdt/src/parameters:normalize-parameters
                    cl-gbdt/src/config/objective:objective-parameters))
    (dolist (plist '((42) (:max-depth 2 42) (42 2 :objective)))
      (ok (eq :passed (call-verdict target (list plist)))
          (format nil "~S must signal DATA-ERROR for ~S" target plist)))))

(deftest objective-parameter-snapshots-preserve-nested-values
  (let* ((label (copy-seq "auc"))
         (metrics (list label (list :rmse)))
         (plist (list :metric metrics))
         (before (cl-gbdt/specs/values:parameter-graph-snapshot plist)))
    (ok (eq :passed
            (call-verdict 'cl-gbdt/src/config/objective:objective-parameters (list plist))))
    (setf (car (second metrics)) :l2)
    (ok (not (equal before (cl-gbdt/specs/values:parameter-graph-snapshot plist))))
    (setf (car (second metrics)) :rmse
          (char label 0) #\A)
    (ok (not (equal before (cl-gbdt/specs/values:parameter-graph-snapshot plist)))))
  (let ((cycle (list :auc)))
    (setf (cdr cycle) cycle)
    (let ((before (cl-gbdt/specs/values:parameter-graph-snapshot cycle)))
      (ok (equal before (cl-gbdt/specs/values:parameter-graph-snapshot cycle)))
      (setf (car cycle) :rmse)
      (ok (not (equal before (cl-gbdt/specs/values:parameter-graph-snapshot cycle)))))))

(deftest declared-domains-exclude-what-the-targets-cannot-take
  ;; Every contract here is run by a generator that draws only well-formed calls, so a
  ;; declared argument domain wider than what the target accepts never shows up in
  ;; `every-contract-holds-at-the-fixed-seed': the generator hides it. Each call below is
  ;; admitted by some contract as first written and fails in the target. The contract must
  ;; refuse it -- by an argument spec or by `:pre' -- instead of promising a result for it.
  (dolist (case
           (list (list "a plist whose key position holds a number"
                       'cl-gbdt/src/parameters:normalize-parameters
                       (list (list 42 7)))
                 (list "an objective plist with an invalid key"
                       'cl-gbdt/src/config/objective:objective-parameters
                       (list (list 42 7)))
                 (list "a series built with none of its required initargs"
                       'cl-gbdt/src/training-report:make-training-series
                       (list))
                 (list "a report built without its round count"
                       'cl-gbdt/src/training-report:make-training-report
                       (list))
                 (list "a series whose values vector is adjustable, not simple"
                       'cl-gbdt/src/training-report:make-training-series
                       (list :index 0 :metric "l2"
                             :values (make-array 1 :adjustable t :initial-element 1d0)))
                 (list "a history naming a dataset its names do not reach"
                       'cl-gbdt/src/training/history:training-report-from-history
                       (list (list (list (list 4 (copy-seq "l2") 1d0)))
                             1 (list nil nil nil nil)))
                 (list "a history entry that is a vector, not a list"
                       'cl-gbdt/src/training/history:training-report-from-history
                       (list (list (list (vector 0 (copy-seq "l2") 1d0)))
                             1 (list nil nil nil nil)))))
    (destructuring-bind (description name arguments) case
      (testing description
        (let ((verdict (call-verdict name arguments)))
          (ok (member verdict '(:refused :rejected))
              (format nil "~S on ~S is ~S, which must be :refused or :rejected" name
                      arguments verdict))))))
  (testing "a history entry naming its metric with a freshly made string is admitted"
    ;; The other direction: `(member "l2" ...)' compares with EQL, so it admits only the very
    ;; string objects written in the spec and refuses the metric names a backend returns.
    (ok (eq :passed (call-verdict 'cl-gbdt/src/training/history:training-report-from-history
                                  (list (list (list (list 0 (copy-seq "l2") 1d0)))
                                        1 (list nil nil nil nil))))
        "a fresh \"l2\" is a metric name like any other")))

(deftest declared-domains-admit-what-the-targets-take
  ;; The other direction. A contract whose declared domain is only what its generator samples
  ;; refuses calls the API documents as valid -- a backend-specific key, a round count past a
  ;; sampling bound -- and so would misreport correct callers. Each call below is documented
  ;; cl-gbdt usage outside every generator's range; the contract must admit it and it must pass.
  (dolist (case
           (list (list "a backend-specific key, which no allowlist names"
                       'cl-gbdt/src/parameters:normalize-parameters
                       (list (list :feature-fraction 1/3 :min-sum-hessian-in-leaf 1d-3)))
                 (list "a string key, the same key to the function as its keyword"
                       'cl-gbdt/src/parameters:normalize-parameters
                       (list (list "num_leaves" 31)))
                 (list "a value no sampling set holds"
                       'cl-gbdt/src/parameters:normalize-parameters
                       (list (list :tree-learner :data :metric (list "auc" "l2"))))
                 (list "counts far past the generator's"
                       'cl-gbdt/src/config/prediction-shape:contrib-shape
                       (list 930000 10000 30))
                 (list "a subnormal single"
                       'cl-gbdt/src/config/objective:objective-single-float
                       (list 1d-40))
                 (list "a real that overflows binary32"
                       'cl-gbdt/src/config/objective:objective-single-float
                       (list 1d100))
                 (list "positive infinity"
                       'cl-gbdt/src/config/objective:objective-single-float
                       (list sb-ext:double-float-positive-infinity))
                 (list "negative infinity"
                       'cl-gbdt/src/config/objective:objective-single-float
                       (list sb-ext:double-float-negative-infinity))
                 (list "a series at a large index"
                       'cl-gbdt/src/training-report:make-training-series
                       (list :index 100000 :metric "l2" :values (vector 1d0 nil)))
                 (list "a report of many rounds and an infinite best score"
                       'cl-gbdt/src/training-report:make-training-report
                       (list :num-rounds 100000 :best-iteration 99999
                             :best-score sb-ext:double-float-negative-infinity))
                 (list "dataset names given as a vector, which the docstring's sequence allows"
                       'cl-gbdt/src/training/history:training-report-from-history
                       (list (list (list (list 0 (copy-seq "l2") 1d0))) 1 (vector nil)))
                 (list "a history over nine datasets and many rounds"
                       'cl-gbdt/src/training/history:training-report-from-history
                       (list (list (list (list 8 (copy-seq "ndcg@5") 0.5d0)))
                             100000 (make-list 9)))))
    (destructuring-bind (description name arguments) case
      (testing description
        (let ((verdict (call-verdict name arguments)))
          (ok (eq :passed verdict)
              (format nil "~S on ~S is ~S, which must be :passed" name arguments
                      verdict)))))))

(defun bundle-names (names)
  "The subset of NAMES, registry names, this bundle defined: home package under
CL-GBDT/SPECS/, or -- for a Function Spec, named by its target -- under CL-GBDT/SRC/."
  (remove-if-not (lambda (name)
                   (or (home-package-prefix-p name "CL-GBDT/SPECS/")
                       (home-package-prefix-p name "CL-GBDT/SRC/")))
                 names))

(deftest register-specifications-fills-a-fresh-registry
  ;; After `cl-spec:clear-registry', or under a freshly bound `cl-spec:*registry*', the
  ;; definitions are gone; this is the call that puts them back without reloading cl-spec.
  ;; Names alone would not show the contracts can run -- a Function Spec registers even when a
  ;; spec or generator it names is missing -- so every definition is also run there.
  (let ((registry (cl-spec:make-hash-table-registry)))
    (let ((cl-spec:*registry* registry))
      (handler-bind ((style-warning #'muffle-warning))
        (register-specifications)))
    (testing "every contract, property, spec and generator of the bundle is registered again"
      (ok (null (set-exclusive-or (cl-spec:list-function-specs registry) (contract-names)))
          "the contracts are back")
      (ok (null (set-exclusive-or (cl-spec:list-properties registry) (property-names)))
          "the properties are back")
      (ok (null (set-exclusive-or (bundle-names (cl-spec:list-specs registry))
                                  (bundle-names (cl-spec:list-specs))))
          "the named specs are back")
      (ok (null (set-exclusive-or (bundle-names (cl-spec:list-generators registry))
                                  (bundle-names (cl-spec:list-generators))))
          "the generators are back"))
    (testing "every definition runs against that registry alone"
      (let ((cl-spec:*registry* registry))
        (dolist (name (contract-names))
          (ok (eq :passed (cl-spec:property-result-status
                           (cl-spec:check-function name :trials 20 :seed +seed+)))
              (format nil "~S runs in the fresh registry" name)))
        (dolist (name (property-names))
          (ok (eq :passed (cl-spec:property-result-status
                           (cl-spec:run-property name :profile :smoke :seed +seed+)))
              (format nil "~S runs in the fresh registry" name)))))))
