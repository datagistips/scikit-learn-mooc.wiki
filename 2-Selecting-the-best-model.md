# VIDEO OVERFITTING AND UNDERFITTING

```
size of data, underfit, overfit, noise, expressivity, degree polynomial, degrees of freedom, flexibility, structure or variation of the data ? generative process, constrained, generalize
```

- 2 and 5 degree better than 1 and 9 degree polynomial
- overfit : not enough data, too much noise
- underfit : plenty of data, little noise
- overfit : fit data seen, do not generalize
- underfit : no noise but limited by their expressivity

----

# THE FRAMEWORK AND WHY DO WE NEED IT

https://github.com/INRIA/scikit-learn-mooc/blob/master/notebooks/cross_validation_train_test.ipynb

```
training error, emprirical error
testing error, generalization error
ShuffleSplit, DecisionTreeRegressor, 
return_estimator, cross_val_score, 
mean_absolute_error, target mean and sd, comparison with mean absolute error
```

## DecisionTreeRegressor
```
DecisionTreeRegressor
```
regressor = DecisionTreeRegressor(random_state=0)
regressor.fit(data, target)

## Training error
### Full Dataset
target_predicted = regressor.predict(data)
score = mean_absolute_error(target, target_predicted)

### After split
data_train, data_test, target_train, target_test = train_test_split(
    data, target, random_state=0)
target_predicted = regressor.predict(data_train)
score = mean_absolute_error(target_train, target_predicted)

> empirical error or training error.
> generalization error or testing error

## ShuffleSplit and neg_mean_absolute_error
```
ShuffleSplit
neg_mean_absolute_error
```
cv = ShuffleSplit(n_splits=40, test_size=0.3, random_state=0)
cv_results = cross_validate(
    regressor, data, target, cv=cv, scoring="neg_mean_absolute_error")

cv_results["test_error"] = -cv_results["test_score"]

### (plots)

### 46.36 +/- 1.17 k\\$.
Note that the standard deviation is much smaller than the mean: we could summarize that our cross-validation estimate of the testing error is 46.36 +/- 1.17 k\\$.

### Unlimited amount of test data

if we were to train a single model on the full dataset (without cross-validation) and then later had access to an unlimited amount of test data, we would expect its true testing error to fall close to that region.

### Compare target range, mean and sd to mean error
The target variable ranges from close to 0 k$ up to 500 k$ and, with a standard deviation around 115 k$.

We notice that the mean estimate of the testing error obtained by cross-validation is a bit smaller than the natural scale of variation of the target variable. Furthermore, the standard deviation of the cross validation estimate of the testing error is even smaller.

### Mean absolute percentage error
We recall that our model makes, on average, an error around 47 k$. With this information and looking at the target distribution, such an error might be acceptable when predicting houses with a 500 k$. However, it would be an issue with a house with a value of 50 k$. Thus, this indicates that our metric (Mean Absolute Error) is not ideal.

We might instead choose a metric relative to the target value to predict: the mean absolute percentage error would have been a much better choice.

### cross_validate
```
return_estimator = True
cv_results["estimator"]
scores = cross_val_score(regressor, data, target)
```

----

# VIDEO COMPARING TRAIN AND TEST ERRORS

```
inductive bias, size of samples, complexity, noise, remaining prediction errors, sweet spots, thresholds in trees, more trees ~ more d° of freedoms, regularization
```

- Underfit : large training error, and large testing error. Training error pushes testing error
- Overfit : small training error, large testing error.
- Generalize : congrats (sweet spot)
- Different models = different complexity and inductive bias.
- Regularization : simplifies model by changing a parameter

----
# OVERFIT OVER GENERALIZATION UNDERFIT

Vide

----

# EFFECT OF THE SAMPLE SIZE ON CROSS VALIDATION

https://github.com/INRIA/scikit-learn-mooc/blob/master/notebooks/cross_validation_learning_curve.ipynb

```
learning_curve, sample size, plateau, Bayes error rate or irreducible rate
```

- if Bayes error rate, make model more complex.

----

# EXERCISE M2.01

```
StandardScaler, SVC, RBF kernel, model.get_params().keys(), svc__gamma, np.logspace, validation_curve, learning_curve, standard deviation of training when adding samples
```

- SVM ~ Logistic Regression but with optimal weights different
- kernel makes non linear
- gamma controls under/over-fitting in support vector machine with an RBF kernel.
- adding new samples in the dataset does not improve the testing scor
- standard deviation of the training error is decreasing when adding more samples which is not a surprise.

----

# BIAS VERSUS VARIANCE VIDEO

Vide

----

# VALIDATION AND LEARNING CURVE

https://github.com/INRIA/scikit-learn-mooc/blob/master/notebooks/cross_validation_validation_curve.ipynb

```
DecisionTreeRegressor, ShuffleSplit, overfit and memorized, validation curve, max_depth hyperparameter, plot sd + mean to see dispersion of score
```

- max_depth -> train error still > 0 so underfit, but best model so far
- apply several models and check the best one

----

# WRAP UP QUIZZ

wrapup-overfit_questions.ipynb

```
vlines, xlim(x, ymin, ymax), xlabel, ylabel, title
imbalanced : balanced accuracy scoring
return_train_score=True
param_range (nb of neighbors) as rows, axis = 1 (horizontal)
cross validations as columns, axis = 2 (vertical)
train_scores positive when classification
best region between 10 and 100
overfitting with small nb of neighbors, underfitting when 50%
```
## Balanced accuracy
- The **balanced accuracy** in binary and multiclass classification problems to deal with imbalanced datasets. It is defined as the average of **recall** obtained on each class.

----

# MAIN TAKE AWAY

```
systematic errors
label noise, irreducible error
```

- overfitting : size, noise, high flexibility
- underfitting : systematic errors, wrong model, does not capture the repeatable structure
- minimize test error, best trade-off between overfitting for underfitting
- if size increases, less overfitting, but maybe more underfitting
- test error can remain high if variations of target variable not explained bu the features
- label noise, irreducible  error