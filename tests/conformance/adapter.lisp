;;;; adapter.lisp --- An independent, library-free backend used to test the suite.

(uiop:define-package #:cl-gbdt/tests/conformance/adapter
  (:use #:cl)
  (:import-from #:cl-gbdt)
  (:export #:*accept-unsupported-missing* #:*ignore-supported-missing*))

(in-package #:cl-gbdt/tests/conformance/adapter)

(defvar *accept-unsupported-missing* nil)

(defvar *ignore-supported-missing* nil)

(defclass example-backend (cl-gbdt:backend) ())
(defclass example-dataset (cl-gbdt:dataset) ())
(defclass example-booster (cl-gbdt:booster) ())

(cl-gbdt:register-backend :conformance-example 'example-backend)

(defmethod cl-gbdt:initialize-backend ((backend example-backend) &key path)
  (declare (ignore path))
  (setf (cl-gbdt:backend-capabilities backend)
        (list :evaluation-history t :prediction-shape t :custom-objective t :custom-evaluation t
              :missing-value *ignore-supported-missing*)))

(defmethod cl-gbdt:shutdown-backend ((backend example-backend))
  (declare (ignore backend)))

(defun require-capability (backend capability)
  (unless (cl-gbdt:backend-supports-p backend capability)
    (error 'cl-gbdt:capability-unavailable
           :backend (cl-gbdt:backend-name backend) :capability capability)))

(defun reject-argument (backend argument)
  (error 'cl-gbdt:unsupported-argument :backend (cl-gbdt:backend-name backend)
                                     :argument argument))

(defmethod cl-gbdt:make-dataset ((backend example-backend) matrix
                                 &key label missing categorical-features &allow-other-keys)
  (when (and missing (not *accept-unsupported-missing*))
    (require-capability backend :missing-value)
    (unless (realp missing) (reject-argument backend :missing)))
  (when categorical-features (require-capability backend :categorical-features))
  (when (typep matrix 'cl-gbdt:csr-matrix) (require-capability backend :sparse-input))
  (cl-gbdt:make-handle 'example-dataset (cons matrix label) backend :dataset))

(defun data-matrix (dataset)
  (car (cl-gbdt:handle-live-pointer dataset)))

(defun data-labels (dataset)
  (cdr (cl-gbdt:handle-live-pointer dataset)))

(defmethod cl-gbdt:dataset-num-rows ((dataset example-dataset))
  (array-dimension (data-matrix dataset) 0))

(defmethod cl-gbdt:dataset-num-features ((dataset example-dataset))
  (array-dimension (data-matrix dataset) 1))

(defmethod cl-gbdt:free-dataset ((dataset example-dataset))
  (cl-gbdt:release-handle dataset (constantly nil)))

(defmethod cl-gbdt:free-booster ((booster example-booster))
  (cl-gbdt:release-handle booster (constantly nil)))

(defun leaf-index (model matrix row)
  (if (< (aref matrix row 0) (first model)) 1 2))

(defun scores (model matrix)
  (let* ((rows (array-dimension matrix 0))
         (result (make-array (list rows 1) :element-type 'double-float)))
    (dotimes (row rows result)
      (setf (aref result row 0) (nth (leaf-index model matrix row) model)))))

(defun gradients (scores labels)
  (let* ((shape (array-dimensions scores))
         (gradient (make-array shape))
         (hessian (make-array shape :initial-element 1d0)))
    (dotimes (row (length labels))
      (setf (aref gradient row 0) (- (aref scores row 0) (aref labels row))))
    (values gradient hessian)))

(defun update-leaves (booster objective)
  (let* ((model (cl-gbdt:handle-live-pointer booster))
         (dataset (cl-gbdt:booster-training-set booster))
         (matrix (data-matrix dataset))
         (current (scores model matrix))
         (gradients (vector 0d0 0d0 0d0))
         (hessians (vector 0d0 0d0 0d0)))
    (multiple-value-bind (gradient hessian)
        (if objective
            (funcall objective current)
            (gradients current (data-labels dataset)))
      (dotimes (row (array-dimension matrix 0))
        (let ((leaf (leaf-index model matrix row)))
          (incf (aref gradients leaf) (aref gradient row 0))
          (incf (aref hessians leaf) (aref hessian row 0))))
      (loop :for leaf :from 1 :to 2
            :when (plusp (aref hessians leaf))
              :do (decf (nth leaf model)
                        (/ (aref gradients leaf) (* 2d0 (aref hessians leaf)))))))
  t)

(defmethod cl-gbdt:update-one-iteration ((booster example-booster))
  (update-leaves booster nil))

(defmethod cl-gbdt:predict ((booster example-booster) matrix
                            &key missing num-iteration &allow-other-keys)
  (let ((backend (cl-gbdt:handle-backend booster))
        (model (cl-gbdt:handle-live-pointer booster)))
    (when missing (require-capability backend :missing-value))
    (when (typep matrix 'cl-gbdt:csr-matrix) (require-capability backend :sparse-input))
    (when (eq num-iteration :best) (reject-argument backend :num-iteration))
    (let ((results (scores model matrix)))
      (values results (array-dimensions results)))))

(defun booster-datasets (booster)
  (let ((training (cl-gbdt:booster-training-set booster)))
    (when training
      (cons training (cl-gbdt:booster-validation-sets booster)))))

(defmethod cl-gbdt:evaluation ((booster example-booster))
  (let ((model (cl-gbdt:handle-live-pointer booster)))
    (values
     (loop :for data :in (booster-datasets booster)
           :for index :from 0
           :for prediction := (scores model (data-matrix data))
           :for labels := (data-labels data)
           :collect (list index "fixture-loss"
                          (/ (loop :for label :across labels :for row :from 0
                                   :sum (expt (- (aref prediction row 0) label) 2))
                             (length labels))))
     (list :value-source :library-doubles))))

(defun initial-model (data)
  (let ((matrix (data-matrix data))
        (labels (data-labels data)))
    (list (/ (+ (loop :for label :across labels :for row :from 0
                      :when (zerop label) :maximize (aref matrix row 0))
                (loop :for label :across labels :for row :from 0
                      :unless (zerop label) :minimize (aref matrix row 0)))
             2d0)
          0d0 0d0)))

(defun history-series (entries names)
  (loop :for (index metric) :in (remove-duplicates
                                 (mapcar (lambda (entry) (subseq entry 0 2)) entries)
                                 :test #'equal)
        :collect (cl-gbdt:make-training-series
                  :index index :name (nth index names) :metric metric
                  :values (coerce (loop :for (other-index other-metric value) :in entries
                                        :when (and (= index other-index)
                                                   (string= metric other-metric))
                                          :collect value)
                                  'simple-vector))))

(defmethod cl-gbdt:train ((backend example-backend) dataset
                          &key (num-rounds 4) valid-sets (record-history t)
                            objective evaluation early-stopping &allow-other-keys)
  (when early-stopping (require-capability backend :early-stopping))
  (when (and evaluation (not record-history)) (reject-argument backend :evaluation))
  (let* ((datasets (mapcar (lambda (entry) (if (consp entry) (cdr entry) entry)) valid-sets))
         (names (cons nil (mapcar (lambda (entry) (when (consp entry) (car entry))) valid-sets)))
         (booster (cl-gbdt:make-handle 'example-booster (initial-model dataset) backend :booster
                                      :training-set dataset :validation-sets datasets))
         (history nil)
         (complete nil))
    (unwind-protect
         (progn
           (dotimes (round num-rounds)
             (update-leaves booster objective)
             (when record-history
               (dolist (entry (cl-gbdt:evaluation booster)) (push entry history))
               (when evaluation
                 (loop :for data :in (booster-datasets booster)
                       :for index :from 0
                       :do (multiple-value-bind (name value)
                               (funcall evaluation (cl-gbdt:predict booster (data-matrix data))
                                        index)
                             (push (list index name value) history))))))
           (let ((report (cl-gbdt:make-training-report
                          :series (history-series (nreverse history) names)
                          :num-rounds num-rounds)))
             (setf complete t)
             (values booster report)))
      (unless complete (cl-gbdt:free-booster booster)))))

(defmethod cl-gbdt:model-to-string ((booster example-booster) &key num-iteration)
  (when (eq num-iteration :best)
    (reject-argument (cl-gbdt:handle-backend booster) :num-iteration))
  (prin1-to-string (cl-gbdt:handle-live-pointer booster)))

(defmethod cl-gbdt:save-model ((booster example-booster) path &key num-iteration)
  (let ((model (cl-gbdt:model-to-string booster :num-iteration num-iteration)))
    (with-open-file (output path :direction :output :if-exists :supersede)
      (write-line model output))))

(defmethod cl-gbdt:load-model ((backend example-backend) path)
  (with-open-file (input path)
    (let ((*read-eval* nil))
      (cl-gbdt:make-handle 'example-booster (read input) backend :booster))))

(defmethod cl-gbdt:feature-importance ((booster example-booster) &key num-iteration
                                                                      &allow-other-keys)
  (cl-gbdt:handle-live-pointer booster)
  (when (eq num-iteration :best)
    (reject-argument (cl-gbdt:handle-backend booster) :num-iteration))
  (let ((result (make-array (cl-gbdt:dataset-num-features (cl-gbdt:booster-training-set booster))
                            :element-type 'double-float :initial-element 0d0)))
    (setf (aref result 0) 1d0)
    result))
