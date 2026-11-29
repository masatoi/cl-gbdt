;;;; objective.lisp --- Executable contracts for `train''s custom-objective helpers.
;;;;
;;;; `objective-single-float' converts reals to binary32 and signals `unsupported-element-type'
;;;; for other inputs. Its cases distinguish finite results, signed infinity and NaN.
;;;;
;;;; `objective-parameters' is where the enumerated-not-prefix-matched rule lives: `app' is a
;;;; LightGBM alias for `objective' and `apps' is not. The alias list below is restated from
;;;; that function's `*objective-parameter-names*' docstring -- measured against the vendored
;;;; library -- rather than imported, so that editing the variable is caught here instead of
;;;; silently redefining the contract. The generated keys mix true aliases, in keyword and
;;;; string spellings and cases, with near misses that must survive.

(uiop:define-package #:cl-gbdt/specs/objective
  (:use #:cl)
  (:import-from #:cl-spec/definitions
                #:defgenerator
                #:defproperty
                #:defspec
                #:defspec-function)
  (:import-from #:cl-gbdt/src/conditions
                #:unsupported-element-type)
  (:import-from #:cl-gbdt/src/config/objective
                #:objective-parameters
                #:objective-single-float)
  (:import-from #:cl-gbdt/specs/values
                #:draw-finite-double
                #:pairs-plist
                #:parameter-value
                #:plist-pairs)
  (:export #:objective-parameters-ends-with-the-one-canonical-objective
           #:objective-parameters-keeps-every-other-entry-in-order
           #:objective-parameters-is-idempotent))

(in-package #:cl-gbdt/specs/objective)

(defparameter *objective-aliases*
  '("objective" "objective_type" "app" "application" "loss")
  "The five spellings LightGBM 4.7.0 honours for `objective', as a parameter string names
them. Restated, not imported -- see this file's header.")

(defun objective-alias-p (key)
  "True when KEY, a keyword or string, names LightGBM's `objective' parameter."
  (member (substitute #\_ #\- (string-downcase (string key))) *objective-aliases*
          :test #'string=))

(defun within-single-rounding-p (result value)
  "True when RESULT is the signed, nearest-even binary32 rounding of finite VALUE."
  (let ((difference (- (rational value) (rational result)))
        (spacing (rational least-positive-single-float)))
    (unless (zerop result)
      (multiple-value-bind (mantissa exponent sign) (integer-decode-float result)
        (let ((radix (float-radix result)))
          ;; At an exact power of the radix the step toward zero is smaller.
          (when (and (minusp (* sign difference))
                     (= mantissa (expt radix (1- (float-digits result)))))
            (decf exponent))
          (setf spacing (max spacing (expt radix exponent))))))
    (let ((twice-distance (* 2 (abs difference)))
          (sign (if (floatp value) (float-sign value) (if (minusp value) -1 1))))
      ;; Exact distances alone cannot distinguish positive and negative zero.
      (and (= (float-sign result) sign)
           (or (< twice-distance spacing)
               (and (= twice-distance spacing) (evenp (sb-kernel:single-float-bits result))))))))

(defun single-rounding-case (value)
  "Classify an objective element by the binary32 result required of it."
  (cond ((not (realp value)) :not-real)
        ((and (floatp value) (sb-ext:float-nan-p value)) :nan)
        ;; The last finite value is 2^128 - 2^104. Exactly half a step above it,
        ;; ties-to-even carries into exponent 128. Infinities also satisfy this bound.
        ((>= (abs value) (- (ash 1 128) (ash 1 103))) :infinity)
        (t :finite)))

(defgenerator objective-single-float-arguments ()
  (list (case (random 17)
          (0 (- (random 2000001) 1000000))
          ((1 2) (draw-finite-double))
          (3 (- (random 2000.0) 1000.0))
          (4 (/ (1+ (random 1000)) (+ 2 (random 999))))
          ;; A subnormal single, and the largest single, as doubles: the two ends of the range.
          (5 (* (1+ (random 1000)) 1d-42))
          (6 (if (zerop (random 2))
                 (coerce most-positive-single-float 'double-float)
                 (coerce most-negative-single-float 'double-float)))
          (7 (format nil "~D" (random 100)))
          (8 (zerop (random 2)))
          (9 :gradient)
          (10 #\x)
          (11 (list (random 10)))
          ;; Exact values and both sides of the binary32 midpoint above one.
          (12 (nth (random 4) (list 1 least-positive-single-float
                                    (+ 1 1/33554432) (+ 1 3/33554432))))
          (13 (let ((midpoint (+ (rational most-positive-single-float) (ash 1 103))))
                (* (if (zerop (random 2)) -1 1) (+ midpoint (/ (1- (random 3)) 3)))))
          (14 (if (zerop (random 2)) 1d100 -1d100))
          (15 (if (zerop (random 2)) sb-ext:double-float-positive-infinity
                  sb-ext:double-float-negative-infinity))
          (t (sb-kernel:make-double-float #x7ff80000 0)))))

(defspec-function objective-single-float
  "Round reals to binary32, including signed overflow and IEEE special values."
  (:args (value t))
  (:args-generator objective-single-float-arguments)
  (:cases
   (:finite
    (:when (eq :finite (single-rounding-case value)))
    (:returns single-float)
    (:post (and (not (sb-ext:float-nan-p result))
                (not (sb-ext:float-infinity-p result))
                (within-single-rounding-p result value))))
   (:infinity
    (:when (eq :infinity (single-rounding-case value)))
    (:returns single-float)
    (:post (eql result (if (minusp value) sb-ext:single-float-negative-infinity
                           sb-ext:single-float-positive-infinity))))
   (:nan
    (:when (eq :nan (single-rounding-case value)))
    (:returns single-float)
    (:post (sb-ext:float-nan-p result)))
   (:not-real
    (:when (not (realp value)))
    (:signals (type unsupported-element-type)))))

;;; A generation domain for the Properties below, which only ever see generated keys. `member'
;;; compares with EQL, so as a validator it would refuse a freshly made "objective" string;
;;; it is not used to validate a caller's data anywhere.
(defspec objective-key
  (member :objective :objective-type :app :application :loss
          "objective" "OBJECTIVE" "objective_type" "App"
          :apps :obj :objectives :objective-function :loss-function :app-type
          :applications :losses "apps" "obj"
          :num-class :num-leaves :learning-rate :metric))

;;; `(and (type list) ...)' because a `tuple' alone admits a vector, and `pairs-plist'
;;; destructures lists.
(defspec objective-pairs
  (list-of (and (type list) (tuple objective-key parameter-value)) :max-length 8))

(defproperty objective-parameters-ends-with-the-one-canonical-objective
    ((pairs objective-pairs))
  "Exactly one objective spelling survives, and it is the appended :objective \"none\"."
  (:about objective-parameters)
  (:kind :invariant)
  (:trials (:smoke 20 :normal 200))
  (let ((result (plist-pairs (objective-parameters (pairs-plist pairs)))))
    (and (equal (car (last result)) '(:objective "none"))
         (= 1 (count-if (lambda (pair) (objective-alias-p (first pair))) result)))))

(defproperty objective-parameters-keeps-every-other-entry-in-order
    ((pairs objective-pairs))
  "Every entry that is not an objective spelling -- near misses included -- survives with its
value and in its order."
  (:about objective-parameters)
  (:kind :invariant)
  (:trials (:smoke 20 :normal 200))
  (let ((result (plist-pairs (objective-parameters (pairs-plist pairs)))))
    (equal (butlast result)
           (remove-if (lambda (pair) (objective-alias-p (first pair))) pairs))))

(defproperty objective-parameters-is-idempotent
    ((pairs objective-pairs))
  "Applying it to its own result changes nothing."
  (:about objective-parameters)
  (:kind :idempotence)
  (:trials (:smoke 20 :normal 200))
  (let ((once (objective-parameters (pairs-plist pairs))))
    (equal once (objective-parameters once))))
