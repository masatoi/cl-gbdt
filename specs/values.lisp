;;;; values.lisp --- Value specs and generators the other specification files share.
;;;;
;;;; Most of this file exists because of what cl-spec's check-it backend cannot generate yet:
;;;; `(range double-float ...)' is refused outright, `double-float', `ratio' and `keyword'
;;;; have no generator, and `real' draws single-floats only. cl-gbdt's parameters and
;;;; gradients are overwhelmingly double-floats and ratios, so those are supplied here as
;;;; custom generators. Custom value generators do not shrink: a counterexample keeps its
;;;; doubles exactly as drawn. docs/cl-spec-dogfooding.md records both facts.
;;;;
;;;; A spec here that a Function Spec names as an argument states what the target ACCEPTS; its
;;;; generator, or a whole-call generator, only decides what is SAMPLED. `parameter-key' is the
;;;; pattern: any keyword or string validates, and a fixed set is drawn. Specs used only as
;;;; Property domains (`parameter-value', `parameter-pair') are sampling domains and say so.

;;;; The generator limitations above describe the September 2026 pin. With cl-spec 5b92f71,
;;;; check-it generates double-floats and keywords directly. The generators below still
;;;; exercise a wider range of decimal exponents, real backend keys, and non-integer ratios.

(uiop:define-package #:cl-gbdt/specs/values
  (:use #:cl)
  (:import-from #:alexandria #:random-elt)
  (:import-from #:cl-spec/definitions
                #:defgenerator
                #:defspec)
  (:export #:*parameter-keys*
           #:draw-finite-double
           #:draw-parameter-key
           #:draw-parameter-value
           #:finite-double
           #:finite-double-generator
           #:non-integer-ratio
           #:non-integer-ratio-generator
           #:parameter-graph-snapshot
           #:parameter-key
           #:parameter-key-generator
           #:parameter-pair
           #:parameter-value
           #:pairs-plist
           #:plist-pairs))

(in-package #:cl-gbdt/specs/values)

(defun draw-finite-double ()
  "Return a double-float drawn with `random': a signed integer mantissa scaled by 10^-8 ..
10^8, so a magnitude from 1d-8 to 1d14 or exactly zero.

Well inside single-float range too, so coercing one never overflows on a trapping platform.
A plain function rather than only a generator body because a `defgenerator' body cannot draw
from a registered spec, so the whole-call generators elsewhere call this directly."
  (* (float (- (random 2000001) 1000000) 1d0)
     (expt 10d0 (- (random 17) 8))))

(defgenerator finite-double-generator ()
  (draw-finite-double))

;;; Validates any double-float, infinities included; only the generator is finite.
(defspec finite-double (type double-float)
  (:generator finite-double-generator))

(defun draw-non-integer-ratio ()
  (let* ((denominator (+ 2 (random 999)))
         (numerator (+ (* denominator (random 50)) 1 (random (1- denominator))))
         (ratio (/ numerator denominator)))
    (if (zerop (random 2)) ratio (- ratio))))

(defgenerator non-integer-ratio-generator ()
  (draw-non-integer-ratio))

(defspec non-integer-ratio (type ratio)
  (:generator non-integer-ratio-generator))

(defparameter *parameter-keys*
  '(:num-leaves :learning-rate :min-data-in-leaf :objective :is-unbalance :bagging-fraction
    :feature-fraction :max-depth :lambda-l1 :num-class :verbosity :verbose)
  "Common LightGBM and XGBoost keys sampled alongside fresh strings of arbitrary spelling.")

(defun draw-parameter-string ()
  (coerce (loop :repeat (random 20) :collect (random-elt "aZ3_- .:λΩ")) 'string))

(defun draw-parameter-key ()
  "Draw a backend keyword, another string designator, or a fresh mixed-character string."
  (case (random 5)
    ((0 1) (random-elt *parameter-keys*))
    (2 (let ((key (random-elt '("" "MAX-DEPTH" "ObJeCtIvE" "My--CUSTOM_Key.9"
                                 " NUM-Leaves " #\Q #\- nil speed))))
         (if (stringp key) (copy-seq key) key)))
    (otherwise (draw-parameter-string))))

(defgenerator parameter-key-generator ()
  (draw-parameter-key))

;;; The following note records the original fixed generator. Generated plists can now repeat
;;; those same keys and also introduce fresh strings, ordinary symbols, or characters.

;;; Any keyword or string validates: `normalize-parameters' has no per-key allowlist -- a
;;; backend-specific key passes through, README's Features section says so -- and a string
;;; key is the same key to it (`objective-parameters' relies on that). Only the generator
;;; draws from a fixed set, so that generated plists repeat keys.
(defspec parameter-key (or symbol string character)
  (:generator parameter-key-generator))

(defun draw-parameter-value ()
  "Sample the different native rendering rules, including IEEE specials and compound values."
  (case (random 12)
    (0 (- (random 200001) 100000))
    (1 (draw-finite-double))
    (2 (- (random 2000f0) 1000f0))
    (3 (draw-non-integer-ratio))
    (4 (zerop (random 2)))
    (5 (random-elt '(:gbdt :dart :rf :binary :multiclass)))
    (6 (if (zerop (random 2))
           (copy-seq (random-elt '("" "binary:logistic" "rank_xendcg" "miX-2")))
           (draw-parameter-string)))
    (7 (loop :repeat (1+ (random 5)) :collect (random-elt '(:auc :l2 :rmse :mae))))
    (8 (list (random 10) (list :metric (copy-seq (if (zerop (random 2)) "auc" "l2")))))
    (9 (random-elt (list -0f0 -0d0 least-positive-double-float
                         most-positive-double-float (/ 1 (ash 1 1200)) (/ -1 (ash 1 1200)))))
    (otherwise
     (case (random 6)
       (0 sb-ext:single-float-positive-infinity)
       (1 sb-ext:single-float-negative-infinity)
       (2 sb-ext:double-float-positive-infinity)
       (3 sb-ext:double-float-negative-infinity)
       ;; Vary the quiet bit at run time. No floating-point operation constructs a NaN.
       (4 (sb-kernel:make-single-float (+ #x7f800001 (ash (random 2) 22))))
       (5 (sb-kernel:make-double-float (+ #x7ff00000 (ash (random 2) 19)) 1))))))

(defgenerator parameter-value-generator ()
  (draw-parameter-value))

;;; A sampling domain for the Properties' generated values, not a statement of what
;;; `normalize-parameters' accepts (any value -- see its Function Spec). The bounds keep draws
;;; small; the types are the ones a caller writes and the ones the rendering rules differ on.
(defspec parameter-value t
  (:generator parameter-value-generator))

;;; One (KEY VALUE) pair of a Property's sampled plist. A `tuple' alone admits a vector as
;;; well as a list; the helpers below destructure lists.
(defspec parameter-pair
  (and (type list) (tuple parameter-key parameter-value)))

(defun parameter-graph-snapshot (root)
  "Return a finite snapshot of ROOT's conses and strings suitable for comparison with EQUAL."
  (let ((seen (make-hash-table :test #'eq))
        (pending (list root))
        (tokens '()))
    (loop :while pending
          :do (let ((node (pop pending)))
                (typecase node
                  (cons
                   (multiple-value-bind (id seen-p) (gethash node seen)
                     (if seen-p
                         (push (cons :reference id) tokens)
                         (progn
                           (setf (gethash node seen) (hash-table-count seen))
                           (push :cons tokens)
                           (push (cdr node) pending)
                           (push (car node) pending)))))
                  (string (push (copy-seq node) tokens))
                  (t (push (cons :atom node) tokens)))))
    (nreverse tokens)))

(defun pairs-plist (pairs)
  "Return the plist whose key/value pairs are PAIRS, a list of (KEY VALUE) lists, in order."
  (loop :for (key value) :in pairs :append (list key value)))

(defun plist-pairs (plist)
  "Return PLIST as a list of (KEY VALUE) lists, in order."
  (loop :for (key value) :on plist :by #'cddr :collect (list key value)))
