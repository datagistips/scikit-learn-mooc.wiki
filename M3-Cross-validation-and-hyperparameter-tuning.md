```
gridSearchCV nested in cross_validate
cv_results = cross_validate(
    model_grid_search, data, target, cv=3, return_estimator=True)
for fold_idx, estimator in enumerate(cv_results["estimator"]):
estimator.best_params_
unstable hyperparameters
```

## GridSearchCV alone
- gridsearchCV alone : for each combination of values, K fold to compute mean score. If cv = 10, 10 models averaged.
- objective : find a representative mean score for each combination
- Then best_params = best combination of values.
- we can test the accuracy of the best model on data_test, target_test

## Stability of hyperparameters
- source of variations : hyperparameters values or test scores ?
- (cv = 3 volontairement bas pour des raisons de calcul)
- best params can change when changing folds
- Obtaining models with unstable hyperparameters would be an issue in practice. Indeed, it would become difficult to set them.

## Pas compris
- Pourquoi deux cross validation ? : cv de GridSearchCV et cv de cross_validate (internal cross validation to find best hyperparameters values)