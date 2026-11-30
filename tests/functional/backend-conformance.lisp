;;;; backend-conformance.lisp --- Run the reusable suite against both native adapters.

(uiop:define-package #:cl-gbdt/tests/functional/backend-conformance
  (:use #:cl #:rove)
  (:import-from #:cl-gbdt)
  (:import-from #:cl-gbdt/conformance)
  (:import-from #:cl-gbdt/src/lightgbm/unified)
  (:import-from #:cl-gbdt/src/xgboost/unified)
  (:import-from #:cl-gbdt/tests/functional/support #:with-backend-library))

(in-package #:cl-gbdt/tests/functional/backend-conformance)

(defun validation-setup (reference-p)
  (lambda (backend matrix labels parameters training)
    (let* ((rows (1- (array-dimension matrix 0)))
           (cols (array-dimension matrix 1))
           (validation (make-array (list rows cols) :element-type (array-element-type matrix))))
      (dotimes (index (array-total-size validation))
        (setf (row-major-aref validation index) (row-major-aref matrix index)))
      (apply #'cl-gbdt:make-dataset backend validation :label (subseq labels 0 rows)
             :parameters parameters (when reference-p (list :reference training))))))

(defun check-conformance (name dataset-parameters training-parameters model-type &key reference-p)
  (with-backend-library (name)
    (cl-gbdt:with-backend (backend (cl-gbdt:open-backend name))
      (multiple-value-bind (passed cases)
          (cl-gbdt/conformance:run-backend-conformance
           backend :dataset-parameters dataset-parameters
           :training-parameters training-parameters :model-type model-type
           :validation-function (validation-setup reference-p) :stream nil)
        (dolist (entry cases)
          (destructuring-bind (operation status &optional detail) entry
            (if (eq status :skip)
                (skip (format nil "~S ~A" operation detail))
                (ok (eq status :pass) (format nil "~S~@[: ~A~]" operation detail)))))
        (ok passed)))))

(deftest lightgbm-backend-conforms
  (let ((dataset-parameters '(:min-data-in-leaf 1 :min-data-in-bin 1
                              :num-threads 1 :verbosity -1)))
    (check-conformance :lightgbm dataset-parameters
                       (append '(:objective "regression" :metric "rmse" :num-leaves 4)
                               dataset-parameters)
                       "txt" :reference-p t)))

(deftest xgboost-backend-conforms
  (check-conformance :xgboost nil
                     '(:objective "reg:squarederror" :eval-metric "rmse"
                       :tree-method "hist" :nthread 1 :max-depth 2)
                     "json"))
