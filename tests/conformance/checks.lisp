;;;; checks.lisp --- Exercise the conformance entry point without built-in adapters.

(uiop:define-package #:cl-gbdt/tests/conformance/checks
  (:use #:cl #:rove)
  (:import-from #:cl-gbdt)
  (:import-from #:cl-gbdt/conformance)
  (:import-from #:cl-gbdt/tests/conformance/adapter
                #:*accept-unsupported-missing* #:*ignore-supported-missing*))

(in-package #:cl-gbdt/tests/conformance/checks)

(deftest independent-adapter-conforms-in-core-only-image
  (ok (not (cl-gbdt:find-backend-class :lightgbm)))
  (ok (not (cl-gbdt:find-backend-class :xgboost)))
  (cl-gbdt:with-backend (backend (cl-gbdt:open-backend :conformance-example))
    (multiple-value-bind (passed cases)
        (cl-gbdt/conformance:run-backend-conformance backend :metric "fixture-loss")
      (ok passed)
      (dolist (operation '(:make-dataset :dataset-num-rows :dataset-num-features :train
                           :update-one-iteration :predict :save-model :load-model
                           :model-to-string :feature-importance :evaluation :free-dataset
                           :free-booster :normal-exit :nonlocal-exit
                           (:predict :prediction-shape) (:train :custom-objective)
                           (:train :custom-evaluation) (:train :early-stopping)
                           (:evaluation :reloaded-model)))
        (ok (member (list operation :pass) cases :test #'equal)))
      (ok (eq :skip (second (assoc :missing-value cases))))
      (ok (member '((:make-dataset :missing-value) :pass) cases :test #'equal)))))

(deftest unsupported-missing-option-cannot-be-silently-accepted
  (let ((*accept-unsupported-missing* t))
    (cl-gbdt:with-backend (backend (cl-gbdt:open-backend :conformance-example))
      (multiple-value-bind (passed cases)
          (cl-gbdt/conformance:run-backend-conformance backend :metric "fixture-loss"
                                                            :stream nil)
        (ok (not passed))
        (ok (equal '((:make-dataset :missing-value))
                   (loop :for (name status) :in cases :when (eq status :fail)
                         :collect name)))))))

(deftest advertised-missing-option-cannot-be-silently-ignored
  (let ((*ignore-supported-missing* t))
    (cl-gbdt:with-backend (backend (cl-gbdt:open-backend :conformance-example))
      (multiple-value-bind (passed cases)
          (cl-gbdt/conformance:run-backend-conformance backend :metric "fixture-loss"
                                                            :stream nil)
        (ok (not passed))
        (ok (equal '((:predict :missing-value))
                   (loop :for (name status) :in cases :when (eq status :fail)
                         :collect name)))))))
