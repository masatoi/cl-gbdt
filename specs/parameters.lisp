;;;; parameters.lisp --- Executable contract and Properties for `normalize-parameters'.
;;;;
;;;; tests/parameters.lisp pins one value per rule (`0.05d0', `1/3', `*print-base*' 16). The
;;;; Properties here state the rules those examples were chosen to illustrate, over generated
;;;; plists: names and order, values that read back as themselves, and independence from the
;;;; caller's printer state.
;;;;
;;;; The printer Property's domain holds symbol values and binds `*print-case*' too. It was
;;;; first written without them, because the implementation `princ'ed a symbol under the
;;;; caller's `*print-case*' -- `:gbdt' rendered as "GBDT" normally and "gbdt" under
;;;; `:downcase'. That was fixed by rendering a symbol as its `symbol-name'; see
;;;; docs/cl-spec-dogfooding.md's "Findings about cl-gbdt".

(uiop:define-package #:cl-gbdt/specs/parameters
  (:use #:cl)
  (:import-from #:alexandria #:proper-list-p)
  (:import-from #:cl-ppcre #:scan)
  (:import-from #:cl-spec/definitions
                #:defgenerator
                #:defproperty
                #:defspec-function)
  (:import-from #:cl-gbdt/src/conditions
                #:data-error)
  (:import-from #:cl-gbdt/src/parameters
                #:normalize-parameters)
  (:import-from #:cl-gbdt/specs/values
                #:draw-parameter-key
                #:draw-parameter-value
                #:parameter-graph-snapshot
                #:pairs-plist
                #:parameter-pair)
  (:export #:normalize-parameters-keeps-order-and-renames-keys
           #:normalize-parameters-values-denote-themselves
           #:normalize-parameters-ignores-the-caller-s-printer))

(in-package #:cl-gbdt/specs/parameters)

(defun string-pair-p (object)
  "True when OBJECT is a (NAME . VALUE) cons of two strings."
  (and (consp object) (stringp (car object)) (stringp (cdr object))))

(defun keys-are-parameter-keys-p (plist)
  "True when each key is a string designator."
  (loop :for key :in plist :by #'cddr :always (typep key '(or string symbol character))))

(defun parameter-name-string (key)
  "Spell KEY using lower-case characters and one underscore for each hyphen."
  (map 'string (lambda (char) (if (char= char #\-) #\_ (char-downcase char))) (string key)))

(defun read-nearest-decimal (text float-format)
  "Parse a native decimal under nearest rounding even when the caller selects another mode."
  (with-standard-io-syntax
    (let ((*read-default-float-format* float-format)
          (*read-eval* nil)
          (modes (sb-int:get-floating-point-modes)))
      (unwind-protect
          (progn
            (sb-int:set-floating-point-modes :rounding-mode :nearest)
            (read-from-string text))
        (apply #'sb-int:set-floating-point-modes modes)))))

(defun finite-number-text-p (value text)
  "True when TEXT is one decimal token for VALUE, including its sign when it rounds to zero."
  (and (scan "\\A[+-]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?\\z" text)
       (sb-int:with-float-traps-masked (:underflow :inexact)
         (let ((expected (if (floatp value) value (coerce value 'double-float))))
           (handler-case
               (and (= (read-nearest-decimal text (type-of expected)) expected)
                    (or (not (zerop expected))
                        (eql (minusp (float-sign expected)) (char= (char text 0) #\-))))
             ((or reader-error arithmetic-error) () nil))))))

(defun parameter-list-text (value)
  "Return the full expected spelling for finite lists of symbols, strings and integers.
Avoid invoking user-defined printers or descending into cycles."
  (let ((seen (make-hash-table :test #'eq)))
    (labels ((supported-p (item)
               (cond ((atom item) (typep item '(or string symbol integer)))
                     ((gethash item seen) (eq (gethash item seen) :done))
                     (t (setf (gethash item seen) :active)
                        (and (proper-list-p item)
                             (every #'supported-p item)
                             (setf (gethash item seen) :done))))))
      (when (supported-p value)
        (let ((circle *print-circle*))
          (with-standard-io-syntax
            (write-to-string value :escape nil :readably nil :circle circle)))))))

(defun expected-parameter-value (value)
  "Freeze strings and the expected list display before calling the target."
  (typecase value
    (string (copy-seq value))
    (cons (or (parameter-list-text value) value))
    (t value)))

(defun denotes-p (value text)
  "True when TEXT denotes VALUE under the corresponding backend rendering rule."
  (and (stringp text)
       (typecase value
         (string (string= value text))
         ((eql t) (string= text "true"))
         (null (string= text "false"))
         (symbol (string= text (symbol-name value)))
         (integer (and (scan "\\A[+-]?[0-9]+\\z" text) (= value (parse-integer text))))
         (float (cond ((sb-ext:float-nan-p value) (string= text "NaN"))
                      ((sb-ext:float-infinity-p value)
                       (string= text (if (minusp value) "-Infinity" "Infinity")))
                      (t (finite-number-text-p value text))))
         (ratio (finite-number-text-p value text))
         (character (string= text (string value)))
         (cons (let ((expected (parameter-list-text value)))
                 (or (null expected) (string= expected text))))
         (t t))))

(defgenerator normalize-parameters-arguments ()
  (let ((length (random 12)))
    (list (loop :for position :below length
                :collect (cond ((oddp position) (draw-parameter-value))
                               ;; An odd plist must fail before even trying its first key.
                               ((and (oddp length) (zerop (random 4))) (random 32))
                               (t (draw-parameter-key)))))))

(defspec-function normalize-parameters
  "An even plist yields one ordered name and value per pair. Any odd plist signals data-error."
  (:args (plist (list-of t)))
  (:args-generator normalize-parameters-arguments)
  (:pre (or (oddp (length plist))
            (and (keys-are-parameter-keys-p plist)
                 (loop :for value :in (rest plist) :by #'cddr
                       :always (or (not (typep value 'ratio))
                                   (<= (abs value) (rational most-positive-double-float)))))))
  (:capture
   (before (parameter-graph-snapshot plist))
   (expected (when (evenp (length plist))
               (loop :for (key value) :on plist :by #'cddr
                     :collect (cons (parameter-name-string key)
                                    (expected-parameter-value value))))))
  (:cases
   (:even-length
    (:when (evenp (length plist)))
    (:returns (list-of (satisfies string-pair-p)))
    (:post (and (= (length result) (length expected))
                (loop :for (key . value) :in expected
                      :for (name . text) :in result
                      :always (and (string= name key) (denotes-p value text)))))
    (:state-post (equal before (parameter-graph-snapshot plist))))
   (:odd-length
    (:when (oddp (length plist)))
    (:signals (type data-error))
    (:state-post (equal before (parameter-graph-snapshot plist))))))

(defproperty normalize-parameters-keeps-order-and-renames-keys
    ((pairs (list-of parameter-pair :max-length 8)))
  "One pair per key, in plist order, with each name lower-cased and hyphens changed to underscores."
  (:about normalize-parameters)
  (:kind :invariant)
  (:trials (:smoke 20 :normal 200))
  (let* ((plist (pairs-plist pairs))
         (before (parameter-graph-snapshot plist))
         (names (loop :for pair :in pairs :collect (parameter-name-string (first pair))))
         (result (normalize-parameters plist)))
    (and (equal before (parameter-graph-snapshot plist))
         (equal names (mapcar #'car result)))))

(defproperty normalize-parameters-values-denote-themselves
    ((pairs (list-of parameter-pair :max-length 8)))
  "Each native value represents the corresponding input, including IEEE specials and lists."
  (:about normalize-parameters)
  (:kind :round-trip)
  (:trials (:smoke 20 :normal 200))
  (let* ((plist (pairs-plist pairs))
         (before (parameter-graph-snapshot plist))
         (expected (loop :for pair :in pairs :collect (expected-parameter-value (second pair))))
         (result (normalize-parameters plist)))
    (and (equal before (parameter-graph-snapshot plist))
         (= (length expected) (length result))
         (every #'denotes-p expected (mapcar #'cdr result)))))

(defproperty normalize-parameters-ignores-the-caller-s-printer
    ((pairs (list-of parameter-pair :max-length 8))
     (metrics (list-of (member :auc :l2 :rmse) :min-length 1 :max-length 4))
     (base (range integer 2 36))
     (radix boolean)
     (float-format (member single-float double-float short-float long-float))
     (print-case (member :upcase :downcase :capitalize))
     (limit (range integer 0 3)))
  "Rendering preserves the full metric names and order across caller printer settings."
  (:about normalize-parameters)
  (:kind :invariant)
  (:trials (:smoke 20 :normal 200))
  (let ((plist (list* :metric metrics (pairs-plist pairs))))
    (with-standard-io-syntax
      (let ((expected (format nil "(~{~A~^ ~})" (mapcar #'symbol-name metrics)))
            (result (normalize-parameters plist)))
        (and (equal expected (cdar result))
             (equal result
                    (let ((*print-base* base)
                          (*print-radix* radix)
                          (*read-default-float-format* float-format)
                          (*print-case* print-case)
                          (*print-length* limit)
                          (*print-level* limit)
                          (*print-pretty* t)
                          (*print-lines* 1)
                          (*print-right-margin* 5))
                      (normalize-parameters plist))))))))
