"""Runnable walkthroughs of har_datasets. Each module is a small pydantic-settings CLI.

=========================  ===================================================================
``python -m demo.quickstart``        load -> flow -> windows -> model -> subject-wise evaluation
``python -m demo.flows``             composing preprocessing: functions, methods and declarative Flows
``python -m demo.features``          the feature modules, alone and combined with FeatureUnion
``python -m demo.sklearn_interop``   cross_val_score / GridSearchCV with subject-wise splits
``python -m demo.deep_learning``     PyTorch models via TorchClassifier, and a raw DataLoader
``python -m demo.cross_dataset``     harmonise datasets, train on one, test on another
``python -m demo.custom_dataset``    write and register your own dataset builder
=========================  ===================================================================
"""
