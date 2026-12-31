;;;; parameters.lisp --- Turning a plist of parameters into backend key/value strings.

(uiop:define-package #:cl-gbdt/src/parameters
  (:use #:cl)
  (:import-from #:alexandria #:proper-list-p)
  (:import-from #:cl-gbdt/src/conditions #:data-error)
  (:import-from #:cl-gbdt/src/config/missing-value #:%float-json)
  ;; src/all re-exports this package. Objective handling imports the two private
  ;; plist and key helpers directly to keep them out of the public API.
  (:export #:normalize-parameters))

(in-package #:cl-gbdt/src/parameters)

(defun parameter-name (key)
  "Return the backend spelling of the parameter KEY.

`:num-leaves' becomes `\"num_leaves\"'. Both backends spell parameters in snake_case, so
the keyword's dashes become underscores and its name is downcased."
  (substitute #\_ #\- (string-downcase (string key))))

(defun ensure-parameter-plist (plist)
  "Return PLIST when it has an even number of elements, or signal `data-error'."
  (when (oddp (length plist))
    (error 'data-error))
  plist)

(defun scalar-parameter-list-p (value)
  "True for a proper, acyclic tree of lists with built-in scalar leaves."
  (let ((seen (make-hash-table :test #'eq)))
    (labels ((plain-list-p (list)
               (multiple-value-bind (plain presentp) (gethash list seen)
                 (when presentp (return-from plain-list-p plain)))
               ;; An unfinished list is a cycle. Reuse a finished shared list's verdict.
               (setf (gethash list seen) nil)
               (setf (gethash list seen)
                     (and (proper-list-p list)
                          (every (lambda (item)
                                   (if (consp item) (plain-list-p item)
                                       (typep item '(or symbol string character number))))
                                 list)))))
      (plain-list-p value))))

(defun parameter-print-cycle-p (value)
  "Does printing VALUE need cycle labels beyond the caller's length and depth limits?"
  ;; Length bounds the CDR chain, level bounds descent into elements. Neither alone
  ;; bounds both. A dotted tail need not be a list and can itself contain a vector.
  (let ((active (make-hash-table :test #'eq)))
    (labels ((walk-list (head depth)
               (let ((tails (make-hash-table :test #'eq)))
                 (loop :for tail := head :then (cdr tail)
                       :for i :from 0
                       :unless (consp tail) :return (walk tail depth)
                       :when (and *print-length* (>= i *print-length*)) :return nil
                       :when (gethash tail tails) :return (null *print-length*)
                       :do (setf (gethash tail tails) t)
                       :thereis (walk (car tail) depth))))
             (walk (node depth)
               (when (and (or (consp node) (typep node '(vector t)))
                          (or (null *print-level*) (< depth *print-level*)))
                 (when (and (null *print-level*) (gethash node active))
                   (return-from walk t))
                 (setf (gethash node active) t)
                 (prog1
                     (if (consp node)
                         (walk-list node (1+ depth))
                         (loop :for i :below (min (length node) (or *print-length* (length node)))
                               :thereis (walk (aref node i) (1+ depth))))
                   (remhash node active)))))
      (unless (and *print-level* *print-length*)
        (walk value 0)))))

(defun parameter-value (value)
  "Render VALUE for a native parameter. Strings pass through, symbols use their names,
and booleans use \"true\" and \"false\". A float produces a bare numeric token and a ratio
is first coerced to double-float. Proper scalar lists use the complete Lisp display."
  (typecase value
    (string value)
    ((eql t) "true")
    (null "false")
    (symbol (symbol-name value))
    ((or float ratio)
     ;; Both libraries accept the JSON float spellings, including the infinities and NaN.
     ;; Preserve the caller's overflow policy for ratios outside double-float range.
     (sb-int:with-float-traps-masked (:underflow :inexact)
       (with-standard-io-syntax
         (%float-json (if (floatp value) value (coerce value 'double-float))))))
    ((or integer character) (with-standard-io-syntax (princ-to-string value)))
    ((or cons vector)
     (if (and (consp value) (scalar-parameter-list-p value))
         (let ((circle *print-circle*)
               (float-format *read-default-float-format*))
           (with-standard-io-syntax
             (let ((*read-default-float-format* float-format))
               (write-to-string value :escape nil :readably nil :circle circle))))
         (let ((*print-case* (if (consp value) :upcase *print-case*))
               (*print-base* 10)
               (*print-radix* nil)
               (*print-circle* (or *print-circle* (parameter-print-cycle-p value))))
           (princ-to-string value))))
    (t (let ((*print-base* 10) (*print-radix* nil))
         (princ-to-string value)))))

(defun normalize-parameters (plist)
  "Return PLIST as a list of (NAME . VALUE) string pairs in order.

Each string, symbol or character key is downcased with hyphens changed to underscores.
Strings pass through as values. Floats use native numeric tokens, including \"Infinity\",
\"-Infinity\" and \"NaN\". Ratios are rendered through double-float. For magnitudes above
most-positive-double-float the conversion depends on the floating-point traps in force.
Proper lists of scalar values use the full Lisp display, such as \"(AUC L2)\" for (:auc :l2).
Circular lists and objects with their own display retain the caller's printer limits.
An odd PLIST signals `data-error' before any key or value is rendered."
  (loop :for (key value) :on (ensure-parameter-plist plist) :by #'cddr
        :collect (cons (parameter-name key) (parameter-value value))))
