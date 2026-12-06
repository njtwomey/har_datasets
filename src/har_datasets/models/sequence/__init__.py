"""Sequence models: classifiers that use the order of windows in time.

Windows of one recording are not independent: activities last, and some tend to follow others. A sequence
model labels a whole chain of windows (see :mod:`har_datasets.core.sequences`) jointly instead of one window at
a time.

* :class:`TwoStageClassifier`: any probabilistic classifier, then a linear-chain CRF on its predicted
  probabilities (Hoefel and Elkan, 2008), or an HMM-style smoother as a baseline.
* :class:`LinearChainCRF`: a linear-chain conditional random field directly on window features.

Both are scikit-learn classifiers whose ``fit``, ``predict`` and ``predict_proba`` take ``sequences=``, the
``(n, 2)`` array of :attr:`~har_datasets.core.windows.Windows.sequences`. :func:`~har_datasets.fit_evaluate`
passes it automatically, so::

    crf = TwoStageClassifier(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)))
    result = hd.fit_evaluate(windows, crf, features="hand_crafted", strategy=folds)

The CRF is trained by maximum likelihood (L-BFGS, an L2 penalty of strength ``1 / C``), with exact
forward-backward inference; ``predict`` returns the most likely sequence of labels (Viterbi) and
``predict_proba`` each window's marginal probabilities. Chains are cut into pieces of at most ``chunk`` windows
for training (transitions are local, and short pieces train much faster), never for prediction.

Modules:

* :mod:`~har_datasets.models.sequence.chain`: chains of windows and exact inference on them (forward-backward,
  Viterbi) in a packed, time-major layout
* :mod:`~har_datasets.models.sequence.crf`: the CRF, its training, and :class:`LinearChainCRF`
* :mod:`~har_datasets.models.sequence.hmm`: the HMM smoother (the counting baseline of the second stage)
* :mod:`~har_datasets.models.sequence.two_stage`: :class:`TwoStageClassifier`

Reference:
    G. Hoefel and C. Elkan. Learning a two-stage SVM/CRF sequence classifier. CIKM, 2008.
"""

from har_datasets.models.sequence.crf import LinearChainCRF
from har_datasets.models.sequence.two_stage import TwoStageClassifier

__all__ = ["LinearChainCRF", "TwoStageClassifier"]
