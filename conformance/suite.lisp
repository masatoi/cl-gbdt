;;;; suite.lisp --- Backend-neutral checks for the portable cl-gbdt API.

(defpackage #:cl-gbdt/conformance
  (:use #:cl)
  (:export #:run-backend-conformance))

(in-package #:cl-gbdt/conformance)

(defun default-fixture ()
  (let ((matrix (make-array '(16 2) :element-type 'double-float))
        (labels (make-array 16 :element-type 'single-float)))
    (dotimes (row 16)
      (setf (aref matrix row 0) (float row 1d0)
            (aref matrix row 1) (float (mod row 3) 1d0)
            (aref labels row) (if (< row 8) 0.0 1.0)))
    (values matrix labels)))

(defun dense-csr (matrix)
  ;; Store every cell so this fixture makes no claim about what absence means.
  (destructuring-bind (rows cols) (array-dimensions matrix)
    (cl-gbdt:make-csr-matrix
     :indptr (loop :for row :from 0 :to rows :collect (* row cols))
     :indices (loop :repeat rows :append (loop :for col :below cols :collect col))
     :values (loop :for i :below (array-total-size matrix) :collect (row-major-aref matrix i))
     :num-columns cols :implicit-value :none)))

(defun require-scores (scores rows)
  (assert (typep scores '(simple-array double-float (* *))))
  (assert (equal (array-dimensions scores) (list rows 1)))
  scores)

(defun same-scores-p (left right)
  (and (equal (array-dimensions left) (array-dimensions right))
       (loop :for i :below (array-total-size left)
             :always (<= (abs (- (row-major-aref left i) (row-major-aref right i))) 1d-6))))

(defun missing-marker (matrix)
  ;; Leave room for adapters that compare at single precision.
  (loop :for candidate :from 999
        :for marker := (float candidate (aref matrix 0 0))
        :for tolerance := (* marker 1d-6)
        :unless (loop :for index :below (array-total-size matrix)
                      :for magnitude := (abs (row-major-aref matrix index))
                      :thereis (<= (abs (- marker magnitude)) tolerance))
          :return marker))

(defun scores-with-missing-row (booster matrix marker)
  (let ((marked (make-array (array-dimensions matrix) :element-type (array-element-type matrix))))
    (dotimes (index (array-total-size matrix))
      (setf (row-major-aref marked index) (row-major-aref matrix index)))
    (dotimes (col (array-dimension matrix 1))
      (setf (aref marked 0 col) marker))
    (require-scores (cl-gbdt:predict booster marked :missing marker)
                    (array-dimension matrix 0))))

(defun require-metric (entries index metric)
  (let ((entry (find-if (lambda (entry)
                          (and (= (first entry) index)
                               (string= (second entry) metric)))
                        entries)))
    (assert (and (= (length entry) 3) (typep (third entry) 'double-float)) ()
      "Expected a double-float value for metric ~S on dataset ~D, got ~S."
      metric index entries)))

(defun require-evaluation-provenance (provenance)
  (ecase (getf provenance :value-source)
    (:library-doubles
     (let ((absent (gensym)))
       (assert (eq (getf provenance :raw absent) absent))))
    (:parsed-text
     (assert (stringp (getf provenance :raw))))))

(defun require-series (report index metric)
  (let ((series (find-if (lambda (series)
                           (and (= (cl-gbdt:training-series-index series) index)
                                (string= (cl-gbdt:training-series-metric series) metric)))
                         (cl-gbdt:training-report-series report))))
    (assert series () "Expected a history for metric ~S on dataset ~D." metric index)
    (let ((values (cl-gbdt:training-series-values series)))
      (assert (typep values 'simple-vector))
      (assert (= (length values) (cl-gbdt:training-report-num-rounds report)))
      (assert (every (lambda (value) (typep value '(or null double-float))) values))
      values)))

(defun expect-refusal (condition-type thunk &optional match)
  (handler-case
      (progn
        (funcall thunk)
        (error "Expected ~S, but the call succeeded." condition-type))
    (cl-gbdt:gbdt-error (condition)
      (unless (and (typep condition condition-type)
                   (or (null match) (funcall match condition)))
        (error "Expected ~S for the tested argument, got ~A." condition-type condition)))))

(defun expect-unsupported-argument (argument thunk)
  (expect-refusal 'cl-gbdt:unsupported-argument thunk
                  (lambda (condition)
                    (search argument
                            (princ-to-string (cl-gbdt:unsupported-argument-argument condition))
                            :test #'char-equal))))

(defstruct suite
  backend matrix labels dataset-parameters training-parameters metric num-rounds model-type
  validation-function stream cases)

(defun record-case (suite name status &optional detail)
  (push (if detail (list name status detail) (list name status)) (suite-cases suite))
  (when (suite-stream suite)
    (format (suite-stream suite) "~&~A ~S~@[ — ~A~]~%" status name detail)))

(defun run-case (suite name thunk)
  (handler-case
      (multiple-value-prog1 (funcall thunk)
        (record-case suite name :pass))
    (error (condition)
      (record-case suite name :fail (princ-to-string condition))
      nil)))

(defmacro check ((suite name) &body body)
  `(run-case ,suite ,name (lambda () ,@body)))

(defun supports-p (suite capability)
  (cl-gbdt:backend-supports-p (suite-backend suite) capability))

(defun run-optional-case (suite capability operation thunk)
  (check (suite (list operation capability))
    (if (supports-p suite capability)
        (funcall thunk)
        (expect-refusal 'cl-gbdt:capability-unavailable thunk
                        (lambda (condition)
                          (eq capability
                              (cl-gbdt:capability-unavailable-capability condition)))))))

(defun make-data (suite input &rest arguments)
  (apply #'cl-gbdt:make-dataset (suite-backend suite) input :label (suite-labels suite)
         :parameters (suite-dataset-parameters suite) arguments))

(defun make-validation-data (suite training)
  (let ((setup (suite-validation-function suite)))
    (if setup
        (funcall setup (suite-backend suite) (suite-matrix suite) (suite-labels suite)
                 (suite-dataset-parameters suite) training)
        (make-data suite (suite-matrix suite)))))

(defun fit (suite dataset &rest arguments)
  (apply #'cl-gbdt:train (suite-backend suite) dataset
         (append arguments (list :num-rounds (suite-num-rounds suite)
                                 :parameters (suite-training-parameters suite)))))

(defun check-dataset-options (suite csr)
  (let* ((matrix (suite-matrix suite))
         (cols (array-dimension matrix 1)))
    (flet ((require-dimensions (dataset)
             (assert (equal (list (cl-gbdt:dataset-num-rows dataset)
                                  (cl-gbdt:dataset-num-features dataset))
                            (array-dimensions matrix)))))
      (run-optional-case suite :missing-value :make-dataset
                         (lambda ()
                           (cl-gbdt:with-dataset (data (make-data suite matrix :missing -999d0))
                             (require-dimensions data))))
      (run-optional-case suite :categorical-features :make-dataset
                         (lambda ()
                           (cl-gbdt:with-dataset
                               (data (make-data suite matrix :categorical-features
                                                (list (if (> cols 1) 1 0))))
                             (require-dimensions data))))
      (run-optional-case suite :sparse-input :make-dataset
                         (lambda ()
                           (cl-gbdt:with-dataset (data (make-data suite csr))
                             (require-dimensions data)))))
    (when (supports-p suite :missing-value)
      (check (suite '(:make-dataset :invalid-missing))
        (expect-unsupported-argument
         "missing"
         (lambda ()
           (cl-gbdt:with-dataset (data (make-data suite matrix :missing "invalid"))
             (declare (ignore data)))))))
    (when (supports-p suite :categorical-features)
      (check (suite '(:make-dataset :invalid-categorical-features))
        (expect-unsupported-argument
         "categorical-features"
         (lambda ()
           (cl-gbdt:with-dataset (data (make-data suite matrix :categorical-features (list cols)))
             (declare (ignore data)))))))))

(defun check-predictions (suite booster csr)
  (let* ((matrix (suite-matrix suite))
         (rows (array-dimension matrix 0)))
    (multiple-value-bind (scores shape)
        (check (suite :predict)
          (multiple-value-bind (scores shape) (cl-gbdt:predict booster matrix)
            (require-scores scores rows)
            (values scores shape)))
      (when scores
        (check (suite '(:predict :prediction-shape))
          (assert (equal shape (and (supports-p suite :prediction-shape)
                                    (array-dimensions scores))))))
      (run-optional-case suite :sparse-input :predict
                         (lambda ()
                           (let ((sparse (require-scores (cl-gbdt:predict booster csr) rows)))
                             (when scores (assert (same-scores-p sparse scores))))))
      (run-optional-case suite :missing-value :predict
                         (lambda ()
                           (let ((marker (missing-marker matrix)))
                             (assert (same-scores-p
                                      (scores-with-missing-row booster matrix (- marker))
                                      (scores-with-missing-row booster matrix marker))))))
      (check (suite '(:predict :best-without-early-stopping))
        (expect-unsupported-argument "num-iteration"
                                     (lambda ()
                                       (cl-gbdt:predict booster matrix :num-iteration :best))))
      scores)))

(defun check-model (suite booster scores)
  (let ((matrix (suite-matrix suite)))
    (check (suite :model-to-string)
      (let ((model (cl-gbdt:model-to-string booster)))
        (assert (and (stringp model) (plusp (length model))))))
    (check (suite '(:model-to-string :best-without-early-stopping))
      (expect-unsupported-argument "num-iteration"
                                   (lambda ()
                                     (cl-gbdt:model-to-string booster :num-iteration :best))))
    (check (suite :feature-importance)
      (let ((scores (cl-gbdt:feature-importance booster)))
        (assert (typep scores '(simple-array double-float (*))))
        (assert (= (length scores) (array-dimension matrix 1)))))
    (check (suite '(:feature-importance :best))
      (expect-unsupported-argument "num-iteration"
                                   (lambda ()
                                     (cl-gbdt:feature-importance booster :num-iteration :best))))
    (uiop:with-temporary-file (:pathname reservation :type "lock")
      (let ((path (make-pathname :type (suite-model-type suite) :defaults reservation)))
        (unwind-protect
             (progn
               (check (suite '(:save-model :best-without-early-stopping))
                 (expect-unsupported-argument "num-iteration"
                                              (lambda ()
                                                (cl-gbdt:save-model booster path
                                                                    :num-iteration :best))))
               (when (check (suite :save-model)
                       (cl-gbdt:save-model booster path)
                       (with-open-file (input path :element-type '(unsigned-byte 8))
                         (assert (plusp (file-length input))))
                       t)
                 (check (suite :load-model)
                   (let ((loaded (cl-gbdt:load-model (suite-backend suite) path)))
                     (assert (not (eq loaded booster)))
                     (cl-gbdt:with-booster (reloaded loaded)
                       (assert (eq (cl-gbdt:handle-backend reloaded) (suite-backend suite)))
                       (assert (null (cl-gbdt:booster-training-set reloaded)))
                       (assert (null (cl-gbdt:booster-validation-sets reloaded)))
                       (check (suite '(:evaluation :reloaded-model))
                         (multiple-value-bind (entries provenance) (cl-gbdt:evaluation reloaded)
                           (assert (null entries))
                           (require-evaluation-provenance provenance)))
                       (let ((predictions (cl-gbdt:predict reloaded matrix)))
                         (require-scores predictions (array-dimension matrix 0))
                         (when scores (assert (same-scores-p predictions scores)))))))))
          (uiop:delete-file-if-exists path))))))

(defun watch-options (metric)
  (list :metric metric :dataset 0 :direction :lower-is-better :rounds 1))

(defun check-early-stopping (suite data)
  (cond
    ((supports-p suite :early-stopping)
     (unless (supports-p suite :custom-evaluation)
       (record-case suite :early-stopping-trigger :skip
                    "Forcing a metric plateau requires custom evaluation."))
     (check (suite '(:train :early-stopping-without-history))
       (expect-unsupported-argument
        "early-stopping"
        (lambda ()
          (cl-gbdt:with-booster
              (trained (fit suite data :record-history nil
                            :early-stopping (watch-options (suite-metric suite))))
            (declare (ignore trained))))))
     (check (suite '(:train :early-stopping))
       (let* ((constant-metric-p (supports-p suite :custom-evaluation))
              (metric (if constant-metric-p "conformance-metric" (suite-metric suite)))
              (evaluation (when constant-metric-p
                            (lambda (scores index)
                              (declare (ignore scores index))
                              (values metric 1d0)))))
         (multiple-value-bind (booster report)
             (fit suite data :num-rounds (max 3 (suite-num-rounds suite))
                  :record-history t :evaluation evaluation :early-stopping (watch-options metric))
           (cl-gbdt:with-booster (trained booster)
             (let ((best (cl-gbdt:training-report-best-iteration report))
                   (series (require-series report 0 metric)))
               (assert (and (integerp best) (<= 1 best (length series))))
               (assert (eql best (cl-gbdt:booster-best-iteration trained)))
               (assert (= (elt series (1- best)) (cl-gbdt:training-report-best-score report)))
               (when constant-metric-p
                 (assert (= (length series) 2))
                 (assert (= best 1))
                 (assert (cl-gbdt:training-report-early-stopped-p report)))))))))
    ((supports-p suite :evaluation-history)
     (run-optional-case suite :early-stopping :train
                        (lambda ()
                          (cl-gbdt:with-booster
                              (trained (fit suite data :record-history t
                                            :early-stopping (watch-options (suite-metric suite))))
                            (declare (ignore trained))))))
    (t
     (record-case suite '(:train :early-stopping) :skip
                  "An isolated early-stopping refusal needs evaluation history."))))

(defun check-training-options (suite data validation)
  (let* ((matrix (suite-matrix suite))
         (rows (array-dimension matrix 0))
         (labels (suite-labels suite))
         (objective-calls 0)
         (evaluation-calls (vector 0 0)))
    (run-optional-case suite :custom-objective :train
                       (lambda ()
                         (multiple-value-bind (booster report)
                             (fit suite data :record-history nil
                                  :objective (lambda (scores)
                                               (require-scores scores rows)
                                               (incf objective-calls)
                                               (let ((gradient (make-array (list rows 1))))
                                                 (dotimes (row rows)
                                                   (setf (aref gradient row 0)
                                                         (- (aref scores row 0) (aref labels row))))
                                                 (values gradient
                                                         (make-array (list rows 1)
                                                                     :initial-element 1d0)))))
                           (cl-gbdt:with-booster (trained booster)
                             (declare (ignore trained))
                             (assert (plusp objective-calls))
                             (assert (= objective-calls
                                        (cl-gbdt:training-report-num-rounds report)))))))
    (run-optional-case suite :custom-evaluation :train
                       (lambda ()
                         (let ((row-counts (vector rows (cl-gbdt:dataset-num-rows validation))))
                           (multiple-value-bind (booster report)
                               (fit suite data :valid-sets (list validation) :record-history t
                                    :evaluation (lambda (scores index)
                                                  (require-scores scores (aref row-counts index))
                                                  (incf (aref evaluation-calls index))
                                                  (values "conformance-metric" (+ 0.5d0 index))))
                             (cl-gbdt:with-booster (trained booster)
                               (declare (ignore trained))
                               (dotimes (index 2)
                                 (let ((series (require-series report index "conformance-metric")))
                                   (assert (plusp (length series)))
                                   (assert (= (aref evaluation-calls index) (length series)))
                                   (assert (every (lambda (value) (= value (+ 0.5d0 index)))
                                                  series)))))))))
    (when (supports-p suite :custom-evaluation)
      (check (suite '(:train :evaluation-without-history))
        (expect-unsupported-argument
         "evaluation"
         (lambda ()
           (cl-gbdt:with-booster
               (trained (fit suite data :record-history nil
                             :evaluation (lambda (scores index)
                                           (declare (ignore scores index))
                                           (values "conformance-metric" 1d0))))
             (declare (ignore trained)))))))
    (check-early-stopping suite data)))

(defun check-handle-lifetimes (suite)
  (let ((matrix (suite-matrix suite))
        (data nil)
        (booster nil))
    (check (suite :normal-exit)
      (cl-gbdt:with-dataset (dataset (make-data suite matrix))
        (setf data dataset)
        (cl-gbdt:with-booster (trained (fit suite dataset :record-history nil))
          (setf booster trained)
          (assert (not (cl-gbdt:handle-released-p trained))))
        (assert (cl-gbdt:handle-released-p booster))
        (assert (not (cl-gbdt:handle-released-p dataset))))
      (assert (cl-gbdt:handle-released-p data)))
    (check (suite :nonlocal-exit)
      (assert
       (eq :escaped
           (block exit
             (cl-gbdt:with-dataset (dataset (make-data suite matrix))
               (setf data dataset)
               (cl-gbdt:with-booster (trained (fit suite dataset :record-history nil))
                 (setf booster trained)
                 (return-from exit :escaped))))))
      (assert (cl-gbdt:handle-released-p booster))
      (assert (cl-gbdt:handle-released-p data)))))

(defun check-booster (suite data validation csr)
  (multiple-value-bind (booster report)
      (check (suite :train)
        (multiple-value-bind (booster report)
            (fit suite data :valid-sets (list (cons "validation" validation))
                 :record-history (supports-p suite :evaluation-history))
          (assert (typep booster 'cl-gbdt:booster))
          (values booster report)))
    (when booster
      (unwind-protect
           (progn
             (check (suite '(:train :report))
               (assert (eq (cl-gbdt:booster-training-set booster) data))
               (assert (equal (cl-gbdt:booster-validation-sets booster) (list validation)))
               (assert (<= 1 (cl-gbdt:training-report-num-rounds report) (suite-num-rounds suite)))
               (if (supports-p suite :evaluation-history)
                   (dotimes (index 2)
                     (require-series report index (suite-metric suite)))
                   (assert (null (cl-gbdt:training-report-series report)))))
             (check (suite :update-one-iteration)
               (cl-gbdt:update-one-iteration booster))
             (check (suite :evaluation)
               (multiple-value-bind (entries provenance) (cl-gbdt:evaluation booster)
                 (dotimes (index 2)
                   (require-metric entries index (suite-metric suite)))
                 (require-evaluation-provenance provenance)))
             (check-model suite booster (check-predictions suite booster csr)))
        (check (suite :free-booster)
          (cl-gbdt:free-booster booster)
          (assert (cl-gbdt:handle-released-p booster))
          (cl-gbdt:free-booster booster)
          (expect-refusal 'cl-gbdt:released-handle-error
                          (lambda () (cl-gbdt:model-to-string booster))))))))

(defun check-operations (suite)
  (let* ((matrix (suite-matrix suite))
         (csr (check (suite :csr-fixture) (dense-csr matrix)))
         (data (check (suite :make-dataset)
                 (let ((dataset (make-data suite matrix)))
                   (assert (typep dataset 'cl-gbdt:dataset))
                   dataset))))
    (when data
      (unwind-protect
           (progn
             (check (suite :dataset-num-rows)
               (assert (= (cl-gbdt:dataset-num-rows data) (array-dimension matrix 0))))
             (check (suite :dataset-num-features)
               (assert (= (cl-gbdt:dataset-num-features data) (array-dimension matrix 1))))
             (when csr
               (check-dataset-options suite csr)
               (let ((validation (check (suite :validation-dataset)
                                   (let ((validation (make-validation-data suite data)))
                                     (assert (typep validation 'cl-gbdt:dataset))
                                     (assert (not (eq validation data)))
                                     validation))))
                 (when validation
                   (unwind-protect
                        (progn
                          (check-booster suite data validation csr)
                          (check-training-options suite data validation))
                     (check (suite :free-validation-dataset)
                       (cl-gbdt:free-dataset validation)
                       (assert (cl-gbdt:handle-released-p validation))))))))
        (check (suite :free-dataset)
          (cl-gbdt:free-dataset data)
          (assert (cl-gbdt:handle-released-p data))
          (cl-gbdt:free-dataset data)
          (expect-refusal 'cl-gbdt:released-handle-error
                          (lambda () (cl-gbdt:dataset-num-rows data))))))
    (check-handle-lifetimes suite)))

(defun run-backend-conformance (backend &key (data-function #'default-fixture)
                                           dataset-parameters training-parameters
                                           validation-function
                                           (metric "rmse") (num-rounds 4) (model-type "json")
                                           (stream *standard-output*))
  "Test thirteen portable dataset and booster operations on an open BACKEND.
Return (values passed-p cases). Test `task-parameters' and
`make-validation-dataset' separately when the adapter implements them.

CASES is a list of (name status &optional detail) entries in execution order. A name is
a keyword or a list of keywords, and the status is :PASS, :FAIL, or :SKIP. STREAM receives
one line per case when non-NIL. The suite frees the handles and files it creates.

DATA-FUNCTION returns a dense floating-point matrix of finite values and a label vector
for a single-output task. It defaults to 16 rows with two features and binary labels. Column 1
(or column 0 on one-column fixtures) must be usable as a categorical feature when advertised.
DATASET-PARAMETERS and TRAINING-PARAMETERS are backend parameter plists for the fixture.
VALIDATION-FUNCTION, if supplied, receives BACKEND, matrix, labels, dataset parameters,
and the training dataset. It returns a new validation dataset for the suite to free.
By default the suite constructs a separate dataset from the same matrix and labels.
METRIC is the name of a finite evaluation metric that those parameters enable.
NUM-ROUNDS is the training budget for the fixture and MODEL-TYPE is its filename extension
without the dot. The caller owns BACKEND and closes it after the suite finishes."
  (let ((suite (make-suite :backend backend :dataset-parameters dataset-parameters
                           :training-parameters training-parameters :metric metric
                           :num-rounds num-rounds :model-type model-type :stream stream
                           :validation-function validation-function)))
    (when (check (suite :backend) (assert (cl-gbdt:backend-open-p backend)) t)
      (dolist (capability '(:sparse-input :evaluation-history :early-stopping :missing-value
                            :categorical-features :prediction-shape :custom-objective
                            :custom-evaluation))
        (unless (supports-p suite capability)
          (record-case suite capability :skip "Capability is unavailable.")))
      (record-case suite :model-slicing :skip "Model slicing has no portable operation.")
      (record-case suite :multidimensional-feature-score :skip
                   "The portable feature-importance result is one-dimensional.")
      (when (check (suite :fixture)
              (multiple-value-bind (matrix labels) (funcall data-function)
                (assert (and (arrayp matrix) (= (array-rank matrix) 2)
                             (> (array-dimension matrix 0) 1) (plusp (array-dimension matrix 1))
                             (vectorp labels) (= (length labels) (array-dimension matrix 0))))
                (setf (suite-matrix suite) matrix (suite-labels suite) labels)
                t))
        (check-operations suite)))
    (let ((cases (nreverse (suite-cases suite))))
      (values (notany (lambda (entry) (eq (second entry) :fail)) cases) cases))))
