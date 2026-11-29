;;;; Preserve the package imported by clients of the cl-gbdt/specs/check-it system.
;;;; The separate filename leaves ASDF free to resolve that system from cl-gbdt.asd.

(uiop:define-package #:cl-gbdt/specs/check-it-package
  (:use #:cl)
  (:nicknames #:cl-gbdt/specs/check-it))
