## Pas compris

Solution: c)

When calling fit(X, y) on a grid-search, X and y will be split by a cross-validation strategy. For instance, if a 10-fold cross-validation was chosen, X and y are divided into 10 folds and 10 models will be trained on 9 folds and tested on the remaining fold. Each model will have used different test fold. The test scores are then averaged for the 10 models.

This operation is repeated for all combinations of hyperparameters. The combination of hyperparameter values with the best average cross-validation score is selected.