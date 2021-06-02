# SET AND GET HYPERPARAMETERS IN SCIKIT-LEARN

> parameter_tuning_manual.ipynb

```
fitted parameters with _
model.set_params(classifier__C)
```

- C : if small, strong regularization
- C : Inverse of regularization strength; must be a positive float. Like in support vector machines, smaller values specify stronger regularization.
- test data chosen to select model not independent from the model, so use new data

----

# EXERCISE M3.01

> parameter_tuning_ex_02
```
ColumnTransformer et passthrough vs drop
train_size 0.2 to 0.8 in train_test_split
OrdinalEncoder(handle_unknown="use_encoded_value",
               unknown_value=-1)
selector(dtype_include=object)
HistGradientBoostingClassifier
model.set_params(classifier__learning_rate = 0.01)
2 for loops for learning rate and max leaf nodes
```

## `HistGradientBoostingClassifier`
- max leaf nodes
- learning rate

## Questions
- max leaf nodes = depth of each tree

----

# HYPERPARAMETER TUNING BY GRID SEARCH

> parameter_tuning_grid_search.ipynb

```
%%time
train_test_split
param_grid w/ learnin rate and max leaf nodes
gridSearchCV, fit, predict, score
predict data_test.iloc[0:5]
best_params_, cv_results_
heatmap with seaborn
```

- cross product or parameters : 4*4 = 16 combinations
- expensive if cross validation
- a diagonal of good parameters : if max leaf nodes rate is increased, learning rate must also be increased
- no unique parameter. 6 good combinations.

----

# HYPERPARAMETER TUNING BY RANDOMIZED SEARCH

> parameter_tuning_randomized_search

```
grid and regularity
> 3 parameters
stochastic and random search
some parameters are not important
train_test_split
RandomizedSearchCV, n_iter = 500
use distribution : param_distributions
pprint best_params
loguniform, loguniform_int
parallel plot log10, log2
```

----

# CROSS VALIDATION AND HYPERPARAMETER TUNING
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

----

# EXERCISE M3.02

```
Pipeline
regressor__C loguniform
with_mean True or False
with_std True or False
```

- scaling ok but centering sometimes no effect
- regularization is ok but no value < 0.001 found in literature
- use parallel plot

----

# QUIZZ M3.02

## Pas compris

Solution: c)

When calling fit(X, y) on a grid-search, X and y will be split by a cross-validation strategy. For instance, if a 10-fold cross-validation was chosen, X and y are divided into 10 folds and 10 models will be trained on 9 folds and tested on the remaining fold. Each model will have used different test fold. The test scores are then averaged for the 10 models.

This operation is repeated for all combinations of hyperparameters. The combination of hyperparameter values with the best average cross-validation score is selected.

----

# WRAP UP QUIZZ

```
mean and std
very different dynamic ranges, preprocessor better than without because values different range (g vs mm)
well structured and not so much noise, so nb neighbors low ok
nb neighbords too high : underfitting
```

- Let us consider that a model is significantly better than another if the its mean test score is better than the mean test score of the alternative by more than the standard deviation of its test score.
- For all those models, the mean test balanced_accuracy is above 0.92 while the best model is around 0.95 +/- 0.04.



