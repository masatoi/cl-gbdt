# Training

Configure a task, monitor validation and save a model at the best iteration.

## Portable task settings

`task-parameters` takes an open backend and a task keyword. It returns a native
parameter plist, the metric name reported by that backend, and its early-stopping
direction. Pass the plist to `train` as `:parameters`. The presets use
`:metric` on LightGBM and `:eval-metric` on XGBoost.

| Task | LightGBM objective / metric | XGBoost objective / metric | Default `predict` output |
|---|---|---|---|
| `:regression` | `regression` / `rmse` | `reg:squarederror` / `rmse` | One predicted target value per row |
| `:binary-classification` | `binary` / `binary_logloss` | `binary:logistic` / `logloss` | One probability of label 1 per row |
| `:multiclass-classification` | `multiclass` / `multi_logloss` | `multi:softprob` / `mlogloss` | One probability per class, in class-label order, per row |
| `:ranking` | `lambdarank` / `ndcg@10` | `rank:ndcg` / `ndcg@10` | One ranking score per row. Higher scores rank first within the query |

Both backends return a two-dimensional prediction array. Supply labels 0 and 1
for binary classification. For multiclass, pass `:num-classes` to
`task-parameters` and use integer labels from zero up to that count minus one.
For ranking, provide each dataset's contiguous query sizes as `:group` and use
relevance grades supported by both libraries. The reported metric is
`"ndcg@10"` on both. LightGBM configures it with `:metric "ndcg" :eval-at 10`
and XGBoost with `:eval-metric "ndcg@10"`. Ranking watches for a higher value.
The other presets watch for a lower value.

To tune a model, append a plist of native training parameters with keys that do
not conflict with the preset or its aliases. For example, pass `:num-leaves`
for LightGBM or `:max-depth` for XGBoost. For a custom choice of objective or
metric, pass your own `:parameters` and set `:early-stopping` to watch that
metric. [LightGBM parameters](https://lightgbm.readthedocs.io/en/v4.7.0/Parameters.html) · [XGBoost parameters](https://xgboost.readthedocs.io/en/stable/parameter.html)

`make-validation-dataset` takes the training dataset and the validation
matrix. It builds a validation dataset on the same backend and shares the
training bins on LightGBM. It accepts the same options as `make-dataset`
apart from `:reference`, including the backend restrictions on dataset parameters.

```lisp
(defun train-and-save-binary (backend-name train-x train-y valid-x valid-y path
                              &key native-parameters)
  (cl-gbdt:with-backend (backend (cl-gbdt:open-backend backend-name))
    (multiple-value-bind (settings metric direction)
        (cl-gbdt:task-parameters backend :binary-classification)
      (cl-gbdt:with-dataset
          (training (cl-gbdt:make-dataset backend train-x :label train-y))
        (cl-gbdt:with-dataset
            (validation (cl-gbdt:make-validation-dataset training valid-x :label valid-y))
          (cl-gbdt:with-booster
              (booster (cl-gbdt:train backend training
                                    :num-rounds 100
                                    :parameters (append settings native-parameters)
                                    :valid-sets (list (cons "valid" validation))
                                    :early-stopping (list :dataset "valid" :metric metric
                                                          :direction direction :rounds 5)))
            (cl-gbdt:save-model booster path :num-iteration :best)))))))
```

Choose a path ending in `.ubj` or `.json` for XGBoost. LightGBM writes its
native text format regardless of extension. Load the file with the corresponding
backend and call `predict` with its default iteration setting. The bundled toy
analysis uses this workflow for classification and regression, then evaluates
each reloaded model on its test split. [Toy datasets example](../../examples/toy-data/README.md)


## Training report

`train` returns two values: the booster, and a `training-report` of the run just
completed. Its `training-report-series` is a list of `training-series`, one per metric per
dataset -- the same (index, metric-name) pairs `evaluation` reports for the trained
booster, in the same order. Each series carries `training-series-index` (0 for the training
set, 1 for the first `:valid-sets` entry, 2 for the second, and so on),
`training-series-metric` (the backend's own name for the metric) and
`training-series-values` (one value per completed iteration, oldest first, `NIL` where a
value could not be read as a real).

`:valid-sets` accepts two element forms, freely mixed in one list: a bare dataset, whose
series carry no name, or a `(name . dataset)` cons, where `name` is a string that becomes
`training-series-name` for every series recorded at that dataset's index. A series always
carries an index; it carries a non-`NIL` name only when the validation set it came from was
given one. The training set is never a `:valid-sets` entry, so its own series are always
index 0 with a `NIL` name -- nothing here invents a name for it, or for a validation set
passed bare. Two validation sets may legitimately share one name; their index, not their
name, is what tells the two apart in the report.

```lisp
(ql:quickload '(:cl-gbdt :cl-gbdt/lightgbm/unified :cl-gbdt/xgboost/unified) :silent t)

(defparameter *eval-matrix*
  (make-array '(8 2) :element-type 'double-float
                      :initial-contents '((0.0d0 0.0d0) (0.0d0 1.0d0) (0.0d0 2.0d0)
                                           (0.0d0 3.0d0) (5.0d0 0.0d0) (5.0d0 1.0d0)
                                           (5.0d0 2.0d0) (5.0d0 3.0d0))))
(defparameter *eval-label*
  (make-array 8 :element-type 'single-float
                 :initial-contents '(0.0 0.0 0.0 0.0 1.0 1.0 1.0 1.0)))

(defun show-report (name backend dataset-parameters booster-parameters reference-p)
  (cl-gbdt:with-dataset (train-set (apply #'cl-gbdt:make-dataset backend *eval-matrix*
                                          :label *eval-label* dataset-parameters))
    (cl-gbdt:with-dataset (valid-set (apply #'cl-gbdt:make-dataset backend *eval-matrix*
                                            :label *eval-label*
                                            (append (when reference-p
                                                      (list :reference train-set))
                                                    dataset-parameters)))
      ;; NOT `with-booster': it binds the primary value only, so a caller who wants the
      ;; report -- `train''s secondary value -- uses `multiple-value-bind' and frees the
      ;; booster itself instead.
      (multiple-value-bind (booster report)
          (cl-gbdt:train backend train-set :num-rounds 5
                          ;; A named :valid-sets entry: a bare dataset would leave
                          ;; TRAINING-SERIES-NAME NIL, same as the training set's own.
                          :valid-sets (list (cons "valid" valid-set))
                          :parameters booster-parameters)
        (unwind-protect
             (progn
               (dolist (series (cl-gbdt:training-report-series report))
                 (format t "~A series: index=~S name=~S metric=~S last=~S~%"
                         name (cl-gbdt:training-series-index series)
                         (cl-gbdt:training-series-name series)
                         (cl-gbdt:training-series-metric series)
                         (aref (cl-gbdt:training-series-values series) 4)))
               (format t "~A best-iteration: ~S~%" name
                       (cl-gbdt:training-report-best-iteration report)))
          (cl-gbdt:free-booster booster))))))

(let ((lgbm (cl-gbdt:open-backend :lightgbm))
      (xgb (cl-gbdt:open-backend :xgboost)))
  (show-report "LightGBM" lgbm
        '(:parameters (:min-data-in-leaf 1 :min-data-in-bin 1 :verbose -1))
        '(:objective "binary" :num-leaves 2 :min-data-in-leaf 1 :min-data-in-bin 1
          :verbose -1 :metric "binary_logloss,auc")
        t)
  (show-report "XGBoost " xgb '()
        '(:objective "binary:logistic" :max-depth 2 :eta 0.5 :verbosity 0
          :eval-metric "logloss" :eval-metric "error")
        nil)
  (cl-gbdt:close-backend lgbm)
  (cl-gbdt:close-backend xgb))
```

Output:

```
LightGBM series: index=0 name=NIL metric="binary_logloss" last=0.35374722486733523d0
LightGBM series: index=0 name=NIL metric="auc" last=1.0d0
LightGBM series: index=1 name="valid" metric="binary_logloss" last=0.35374722486733523d0
LightGBM series: index=1 name="valid" metric="auc" last=1.0d0
LightGBM best-iteration: NIL
XGBoost  series: index=0 name=NIL metric="logloss" last=0.4740770012140274d0
XGBoost  series: index=0 name=NIL metric="error" last=0.0d0
XGBoost  series: index=1 name="valid" metric="logloss" last=0.4740770012140274d0
XGBoost  series: index=1 name="valid" metric="error" last=0.0d0
XGBoost  best-iteration: NIL
```

Dataset 1's series carry the name `"valid"` on both backends; dataset 0's -- the training
set -- stay `NIL` regardless, and so would dataset 1's if `valid-set` had been passed bare
instead of as `(cons "valid" valid-set)`. `training-report-best-iteration`,
`training-report-best-score` and `training-report-early-stopped-p` are all `NIL` above
because that call gave `train` no `:early-stopping` -- see the next section for what fills
them in, and [`:num-iteration :best`](#num-iteration-best) below for what the booster's own
best iteration is then good for.

A malformed `:valid-sets` element signals one of two conditions, kept distinct because they
are different mistakes: a `(name . dataset)` cons whose `name` is not a string signals
`unsupported-argument`, naming `:valid-sets` and the offending element; a cons whose
`dataset` half is not this backend's own kind of handle signals `wrong-backend-reference` --
the same condition a bare wrong-backend dataset already signals elsewhere in this API. Both
are checked before any foreign call. Duplicate names are not one of these mistakes: two
validation sets sharing a name train and report normally, distinguished by index.

### Stopping early: `:early-stopping`

`train` takes `:early-stopping`, a proper property list that ends the run once a watched
metric stops improving. A malformed list, a missing required key, or an invalid value
for a required key signals `unsupported-argument`. Supply all four keys.

| Key | Meaning |
|---|---|
| `:metric` | A string, the metric to watch, spelled the way this backend spells it in `evaluation` -- LightGBM's `"binary_logloss"`, XGBoost's `"logloss"` |
| `:dataset` | Which dataset's copy of that metric to watch: a string naming a `:valid-sets` entry, or an integer index (0 the training set, N+1 the Nth `:valid-sets` entry). A name matching two entries signals `unsupported-argument` -- two entries may share a name, but a watcher has to watch exactly one, so pass the index instead |
| `:direction` | `:lower-is-better` or `:higher-is-better` |
| `:rounds` | A positive integer: how many consecutive non-improving iterations are tolerated before the run stops |

`:direction` is required, and is never inferred, because neither library's C API exposes
whether a metric improves upward or downward -- there is nothing to read it off, and
guessing from the metric's *name* (a lookup table mapping `"logloss"` to "lower" and
`"auc"` to "higher") would be the same guess with a table in front of it. The caller
already knows which way their own metric goes; this API does not pretend to.

`training-report-best-iteration`, `-best-score` and `-early-stopped-p`, and the returned
booster's own `booster-best-iteration`, are filled by a run given `:early-stopping` -- but
not unconditionally: `:num-rounds` zero or negative never lets the watcher see an iteration
at all, and a run every one of whose watched values came back unreadable (see `evaluation`'s
account of a value the backend reported but could not be parsed) never has a real value to
call best, so `-best-iteration` and `-best-score` stay `NIL` in both cases even though
`-early-stopped-p` can still turn `T` in the second one. `NIL` keeps meaning "not
determined" on the report, exactly as it does with no `:early-stopping` at all, never
"iteration 0".

`:early-stopping` together with `:record-history nil` signals `unsupported-argument`: early
stopping needs the very per-iteration evaluation `:record-history nil` exists to skip, and
reading it costs the same whether one series is watched or every series is recorded, so
there is no cheaper middle path to offer a caller who asks for both.

### `:num-iteration :best`

`predict` and `save-model` accept `:num-iteration :best` for supported models.
They include every boosting round through the recorded `booster-best-iteration`,
the 1-based round in the training report. A reloaded model saved this way uses
the saved rounds when you call `predict` with its default `:num-iteration nil`.
The original booster still contains every round.

For `predict`, a positive integer selects a prefix of boosting rounds. A round can
contain several trees. Use `nil` or zero for all rounds. XGBoost accepts integer
limits from 0 through 2,147,483,647 and signals `unsupported-argument` for other
values besides `nil` and `:best`. It checks the model type before applying a
positive limit, including one selected by `:best`. Tree boosters
`gbtree` and `dart` support limits. `gblinear` and unrecognized booster types signal
`unsupported-argument`. If the loaded library lacks `:model-configuration`, a positive
limit signals `capability-unavailable`.

If the booster has no recorded best iteration, `:best` signals
`unsupported-argument`. This occurs when training had no `:early-stopping`,
when the watcher recorded no usable score, or when the booster was loaded from
a model file. To use all available rounds, omit `:num-iteration` or pass `nil`.

LightGBM accepts an explicit integer limit for `save-model` and accepts
`:best` and integer limits for `model-to-string`. XGBoost accepts only
`nil` for `model-to-string` and rejects explicit integer limits for
`save-model`. For `:best`, `save-model` on XGBoost uses a temporary model
slice. It signals `capability-unavailable` if the library lacks slicing and
`foreign-call-error` if the booster type cannot be sliced, as with `gblinear`.
Call `cl-gbdt/xgboost:slice-model` directly to select a specific range.

### Turning recording off: `:record-history`

Recording is not free, and it is on by default. `train` reads the whole evaluation once per
iteration, for every dataset the booster holds. Measured here over 500 rounds on 2000 rows ×
20 columns with two metrics configured, that roughly **doubled** LightGBM's wall-clock
`train` time -- with and without a validation set -- and added roughly **70-80%** to
XGBoost's with one validation set attached. XGBoost with no validation set stayed inside the
measurement noise, that backend evaluating every dataset in one call rather than one call
each. Treat these as orders of magnitude on one machine: run-to-run variance on the same
code is easily ±15%.

`train` therefore takes `:record-history`, `t` by default:

```lisp
(multiple-value-bind (booster report)
    (cl-gbdt:train backend train-set :num-rounds 500 :record-history nil)
  ;; report is a training-report with no series, over 500 rounds.
  (cl-gbdt:free-booster booster))
```

With `:record-history nil` no evaluation is read at all, and `train` costs what it cost
before it recorded anything -- measured against the commit this branch started from, the two
agree within the noise on both backends. The secondary value is still a `training-report`,
never `nil`, so a caller destructuring two values never has to handle two shapes: its
`training-report-series` is empty and its `training-report-num-rounds` is the run's length,
exactly as a run with no metric configured reports.

Recording also decides, on XGBoost, which `:valid-sets` entries `train` accepts at all. An
unlabelled DMatrix is the case this was found through: `XGBoosterUpdateOneIter` trains on it
happily, while `XGBoosterEvalOneIter` refuses it (`label and prediction size not match`). So
with recording on -- the default -- such an entry now fails `train` itself with
`foreign-call-error`, where before this branch it trained normally and failed only a later
`evaluation` call. The general rule is that any configuration whose evaluation path errors
while its update path does not now fails the whole run. `:record-history nil` never reaches
the evaluation path and restores the older behaviour. LightGBM tolerates the same input,
recording finite values, so this is XGBoost-specific in practice.
