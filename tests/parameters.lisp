;;;; parameters.lisp --- Tests for parameter normalization.
;;;;
;;;; Backend-independent, so these need no shared library (layer 1).

(uiop:define-package #:cl-gbdt/tests/parameters
  (:use #:cl #:rove)
  (:import-from #:cl-gbdt))

(in-package #:cl-gbdt/tests/parameters)

(deftest normalize-parameters-returns-name-value-pairs
  (testing "keywords become snake_case names, values become strings"
    (ok (equal '(("objective" . "binary") ("num_leaves" . "31"))
               (cl-gbdt:normalize-parameters '(:objective "binary" :num-leaves 31))))))

(deftest normalize-parameters-rejects-odd-length-plist
  (testing "an odd-length plist signals data-error before checking keys or rendering values"
    (dolist (plist '((:objective) (42) (42 :value :dangling)))
      (ok (handler-case (progn (cl-gbdt:normalize-parameters plist) nil)
            (cl-gbdt:data-error () t))))))

;;; I3: `parameter-value' used bare `princ-to-string', whose output depends on the
;;; caller's own printer bindings and on the value's exact Lisp type -- none of which
;;; a backend's numeric parser understands. Each of the following pins down one row
;;; of the review's confirmed-rejection table.

(deftest normalize-parameters-prints-double-float-without-a-type-marker
  (testing "0.05d0 prints as 0.05, not 0.05d0"
    (ok (equal '(("learning_rate" . "0.05"))
               (cl-gbdt:normalize-parameters '(:learning-rate 0.05d0))))))

;;; Both float types, because fixing one by pinning `*read-default-float-format*' breaks
;;; the other -- and single-float is what a default reader produces, so `:learning-rate
;;; 0.05' is the spelling a caller reaches for first. A first attempt at this fix pinned
;;; the special to `double-float' and turned that spelling into "0.05f0"; this assertion
;;; is what would have caught it.

(deftest normalize-parameters-prints-single-float-without-a-type-marker
  (testing "0.05 -- a single-float, as the default reader produces -- prints as 0.05"
    (ok (equal '(("learning_rate" . "0.05"))
               (cl-gbdt:normalize-parameters '(:learning-rate 0.05))))))

(deftest normalize-parameters-prints-a-ratio-as-a-bare-decimal
  (testing "1/3 becomes a decimal with no type marker"
    (ok (equal '(("bagging_fraction" . "0.3333333333333333"))
               (cl-gbdt:normalize-parameters '(:bagging-fraction 1/3))))))

(deftest normalize-parameters-prints-small-double-float-without-a-type-marker
  (testing "1.0d-7 prints with an e exponent marker, not a d one"
    (ok (equal '(("min_gain_to_split" . "1.0e-7"))
               (cl-gbdt:normalize-parameters '(:min-gain-to-split 1.0d-7))))))

(deftest normalize-parameters-prints-booleans-as-true-and-false
  (testing "T and NIL print as LightGBM's own boolean spelling"
    (ok (equal '(("is_unbalance" . "true"))
               (cl-gbdt:normalize-parameters '(:is-unbalance t))))
    (ok (equal '(("is_unbalance" . "false"))
               (cl-gbdt:normalize-parameters '(:is-unbalance nil))))))

(deftest normalize-parameters-prints-a-ratio-as-a-decimal
  (testing "1/3 prints as a decimal, not a fraction"
    (ok (equal '(("bagging_fraction" . "0.3333333333333333"))
               (cl-gbdt:normalize-parameters '(:bagging-fraction 1/3))))))

(deftest normalize-parameters-output-is-independent-of-the-caller-s-print-base
  (testing "an integer prints in decimal even when the caller has bound *print-base* to 16"
    (let ((*print-base* 16))
      (ok (equal '(("num_leaves" . "31"))
                 (cl-gbdt:normalize-parameters '(:num-leaves 31)))))))

(deftest normalize-parameters-output-is-independent-of-the-caller-s-print-case
  ;; A symbol value used to be `princ'ed under whatever `*print-case*' the caller had bound,
  ;; so `:gbdt' rendered as "GBDT" normally and "gbdt" under :downcase. Found by the
  ;; printer-independence Property in specs/parameters.lisp once its domain held symbols.
  (testing "a symbol value renders as its name whatever *print-case* the caller has bound"
    (dolist (print-case '(:upcase :downcase :capitalize))
      (let ((*print-case* print-case))
        (ok (equal '(("boosting" . "GBDT"))
                   (cl-gbdt:normalize-parameters '(:boosting :gbdt)))
            (format nil "under *print-case* ~S" print-case))))))

(deftest normalize-parameters-prints-metric-lists-with-stable-symbol-case
  (dolist (print-case '(:upcase :downcase :capitalize))
    (let ((*print-case* print-case))
      (ok (equal '(("metric" . "(AUC L2)"))
                 (cl-gbdt:normalize-parameters '(:metric (:auc :l2))))))))

(deftest normalize-parameters-prints-native-ieee-tokens
  (flet ((token (value) (cdar (cl-gbdt:normalize-parameters (list :value value)))))
    (let* ((saved (sb-int:get-floating-point-modes))
           (tokens
             (unwind-protect
                 (progn
                   (sb-int:set-floating-point-modes :traps '(:invalid) :current-exceptions nil
                                                    :accrued-exceptions nil)
                   ;; Construct both NaN kinds from bits at run time, without arithmetic.
                   (append (mapcar #'token
                                   (list sb-ext:single-float-positive-infinity
                                         sb-ext:single-float-negative-infinity
                                         sb-ext:double-float-positive-infinity
                                         sb-ext:double-float-negative-infinity))
                           (loop :for bits :in '(#x7fc00001 #x7f800001)
                                 :collect (token (sb-kernel:make-single-float bits)))
                           (loop :for high :in '(#x7ff80000 #x7ff00000)
                                 :collect (token (sb-kernel:make-double-float high 1)))))
               (apply #'sb-int:set-floating-point-modes saved))))
      (ok (equal '("Infinity" "-Infinity" "Infinity" "-Infinity" "NaN" "NaN" "NaN" "NaN")
                 tokens)))))

(deftest normalize-parameters-ignores-custom-float-pretty-printers
  (let ((*print-pretty* t)
        (*print-pprint-dispatch* (copy-pprint-dispatch)))
    (set-pprint-dispatch 'float (lambda (stream value)
                                  (declare (ignore value))
                                  (write-string "approximate" stream))
                         100)
    (ok (equal '(("float" . "0.05") ("ratio" . "0.5"))
               (cl-gbdt:normalize-parameters '(:float 0.05d0 :ratio 1/2))))))

(deftest normalize-parameters-keeps-entire-compound-values
  (let ((*print-length* 1)
        (*print-level* 1)
        (*print-lines* 1)
        (*print-right-margin* 5)
        (*print-pretty* t)
        (*print-case* :downcase)
        (metrics (list :auc :rmse)))
    (dolist (example '((t "(#1=(AUC RMSE) #1# custom)") (nil "((AUC RMSE) (AUC RMSE) custom)")))
      (destructuring-bind (*print-circle* expected) example
        (ok (equal (list (cons "my__metric.2" expected))
                   (cl-gbdt:normalize-parameters
                    (list "My-_Metric.2" (list metrics metrics "custom")))))))))

(deftest normalize-parameters-can-print-circular-values
  (let ((*print-circle* t)
        (cycle (list :auc)))
    (setf (cdr cycle) cycle)
    (ok (equal '(("metric" . "#1=(AUC . #1#)"))
               (sb-ext:with-timeout 1
                 (cl-gbdt:normalize-parameters (list :metric cycle)))))))

(defstruct (bounded-display-token
             (:print-object (lambda (token stream)
                              (when (> (incf (bounded-display-token-visits token)) 4)
                                (error "The bounded display repeated a cyclic value"))
                              (write-string "metric" stream))))
  (visits 0))

(deftest normalize-parameters-retains-printer-bounds-for-cycles
  (flet ((display (value length level)
           (let ((*print-length* length) (*print-level* level)
                 (*print-circle* nil) (*print-pretty* nil))
             (handler-case (cdar (cl-gbdt:normalize-parameters (list :value value)))
               (error () :unbounded)))))
    (let ((cdr-cycle (list (make-bounded-display-token)))
          (car-cycle (list (make-bounded-display-token) nil))
          (vector-cycle (vector (make-bounded-display-token) nil)))
      (setf (cdr cdr-cycle) cdr-cycle
            (second car-cycle) car-cycle
            (aref vector-cycle 1) vector-cycle)
      ;; The token stops runaway printing before the old bug can exhaust memory.
      (let ((results (list (display cdr-cycle 1 nil)
                           (display car-cycle nil 1)
                           (display vector-cycle nil 1)
                           (display (list vector-cycle) nil 2)
                           (display cdr-cycle nil nil))))
        (ok (equal '("(metric ...)" "(metric #)" "#(metric #)" "(#(metric #))"
                     "#1=(metric . #1#)")
                   results))))))

(deftest normalize-parameters-preserves-list-float-format-and-dotted-pairs
  (let ((*read-default-float-format* 'double-float)
        (*print-circle* nil) (*print-length* nil) (*print-level* nil))
    (ok (equal '(("alpha" . "(0.5)") ("a" . "(1 . 2)") ("b" . "(1 2 3 . 4)"))
               (cl-gbdt:normalize-parameters
                '(:alpha (0.5d0) :a (1 . 2) :b (1 2 3 . 4)))))))

(deftest normalize-parameters-guards-cycles-with-only-one-printer-bound
  (flet ((display (kind length level)
           (let* ((*print-length* length) (*print-level* level)
                  (*print-circle* nil) (*print-pretty* nil)
                  (token (make-bounded-display-token))
                  (value (if (eq kind :vector) (vector token nil) (list token nil))))
             (ecase kind
               (:cdr (setf (cdr value) value))
               (:car (setf (second value) value))
               (:vector (setf (aref value 1) value)))
             (handler-case (cdar (cl-gbdt:normalize-parameters (list :value value)))
               (error () :unbounded)))))
    (ok (equal "#1=(metric . #1#)" (display :cdr nil 1)))
    (ok (equal "#1=(metric #1#)" (display :car 2 nil)))
    (ok (equal "#1=#(metric #1#)" (display :vector 2 nil)))))

(deftest normalize-parameters-renders-in-range-ratios-with-inexact-and-underflow-trapped
  (let* ((saved (sb-int:get-floating-point-modes))
         (tiny (/ 1 (ash 1 1200)))
         (plist (list :third 1/3 :tiny tiny :negative (- tiny) :float 0.05d0))
         (result
           (unwind-protect
               (progn
                 (sb-int:set-floating-point-modes
                  :traps '(:inexact :underflow :overflow) :rounding-mode :nearest
                  :current-exceptions nil :accrued-exceptions nil)
                 (handler-case (cl-gbdt:normalize-parameters plist)
                   (arithmetic-error (condition) (type-of condition))))
             (apply #'sb-int:set-floating-point-modes saved))))
    (ok (equal '(("third" . "0.3333333333333333") ("tiny" . "0.0") ("negative" . "-0.0")
                 ("float" . "0.05"))
               result))))
