;;;; parameters.lisp --- Turning a plist of parameters into backend key/value strings.

(uiop:define-package #:cl-gbdt/src/parameters
  (:use #:cl)
  (:import-from #:cl-gbdt/src/conditions #:data-error)
  ;; `parameter-name' is deliberately not exported: this package is one `src/all.lisp'
  ;; re-exports into `CL-GBDT', so exporting it would publish a private helper as public
  ;; API. `cl-gbdt/src/config/objective' imports it directly instead.
  (:export #:normalize-parameters))

(in-package #:cl-gbdt/src/parameters)

(defun parameter-name (key)
  "Return the backend spelling of the parameter KEY.

`:num-leaves' becomes `\"num_leaves\"'. Both backends spell parameters in snake_case, so
the keyword's dashes become underscores and its name is downcased."
  (substitute #\_ #\- (string-downcase (string key))))

(defun %rational-to-decimal-string (value)
  "Return the ratio VALUE as a decimal string, via `double-float'.

`princ-to-string' on a ratio prints e.g. \"1/3\"; neither backend's numeric
parser accepts a fraction. The coerced double is printed under a matching
`*read-default-float-format*' for the same reason `parameter-value' does it --
otherwise the decimal comes back carrying a `\"d0\"' marker."
  (let ((*read-default-float-format* 'double-float))
    (princ-to-string (coerce value 'double-float))))

(defun parameter-value (value)
  "Return VALUE as the string a backend expects.

`princ' rather than `prin1', so a string is not re-quoted. Integers use
`*print-base*' 10 and `*print-radix*' nil, so an integer
such as `:num-leaves 31' prints as plain decimal digits rather than, say, \"1F\",
whatever the caller has bound `*print-base*' to.

A symbol other than `T' and `NIL' is rendered as its `symbol-name', not printed:
`princ' would lose the package but still apply the caller's `*print-case*', so
`:gbdt' came out as \"GBDT\" or \"gbdt\" depending on a binding the caller may
not know is in force. Lists such as `(:auc :l2)' use the usual upper-case printer
setting for the symbols inside them.

Floats are the subtle case. A float prints with an exponent marker -- `\"0.05d0\"',
`\"0.05f0\"' -- unless its type happens to be `*read-default-float-format*', and
neither backend's numeric parser accepts a marker. Binding that special to any
one type therefore only moves the problem: pinning it to `double-float' fixes
`0.05d0' and breaks `0.05', which is what a default reader produces and so what
a caller most often writes. It is bound instead to the type of the value being
printed, so every float prints bare.

`T' and `NIL' print as LightGBM's spelling for a boolean, `\"true\"'/`\"false\"',
and a ratio is rendered as a decimal rather than `\"1/3\"'."
  (let ((*print-base* 10)
        (*print-radix* nil))
    (typecase value
      (string value)
      ((eql t) "true")
      (null "false")
      (symbol (symbol-name value))
      (ratio (%rational-to-decimal-string value))
      (float (let ((*read-default-float-format* (type-of value)))
               (princ-to-string value)))
      (cons (let ((*print-case* :upcase))
              (princ-to-string value)))
      (t (princ-to-string value)))))

(defun normalize-parameters (plist)
  "Return PLIST as a list of (NAME . VALUE) string pairs, in order.

Nothing is validated or filtered: a backend-specific parameter passes through untouched,
which is what `make-dataset' and `train' promise. Ratios are rendered through double-float.
For magnitudes above most-positive-double-float the conversion depends on the floating-point
traps in force. An odd PLIST signals `data-error' before any value is rendered."
  (when (oddp (length plist))
    (error 'data-error))
  (loop :for (key value) :on plist :by #'cddr
        :collect (cons (parameter-name key) (parameter-value value))))
