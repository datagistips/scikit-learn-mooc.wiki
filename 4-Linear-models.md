## MODULE OVERVIEW & INTUITIONS ON LINEAR MODELS
- Linear models **parametrization**
- Regression and classification
- Fight overfitting using **regularization**
- Even with data showing non-linear relationship

## Vidéo
- **Fast** to train
- lin. reg. and log. reg.

### Linear regression
- ames housing
- predict sale price (growth living are, year built, nb of bathrooms)
- lin. **approximation**
- negative **intercept**
- **learn/tune/adjust coefficients**
- linear_model.LinearRegression() lin_reg
- fit(X, y)
- **fitted curve**
- **min. distance between predictions and data points : errors**
- squared error (np.sum(y - y_pred)**2)
- higher dimensional
- straight **hyperplane** not curvy

### LogisticRegression()
- 0 or 1, integers, blue and red
- log_reg
- **smooth function**
- **probability** of being red or blue
- **confident** to be blue, or 0.5 or bing red or blue
- 2 dimensional, orange and blue
- **line that separates is a straight line** because linear model
- three classes : sum of proba = 1 for one given X value
- **mutually exclusive** : can not be 
- in a region, proba blue close to 0, 0.5 for orange and red
- straight lines : linear model

### Linearly separable
- in some cases, **underfitting, training error high**
- can not capture structure
- **model not linearly separable**
- find new features => may be separable
- **new** features (quantity or temperature) or **transform** original features
- **feature engineering**

### Conclusion
- **Fast, easy to understand**
- linearly separable
- **penalized, regularized** regression
- underfit when, **n_features << n_samples** => engineering
- **when n_features large, difficult to beat linear models** (decision trees, kernel)
- **they can overfit**

### Questions
- Comment savoir si non séparable linéairement ?
- Comment comparer les performances de régressions par rapport à arbres de décision, etc... pour classification ?

### Quizz
- **Ridge** regression is a regularized version of traditional linear regression.

## LINEAR REGRESSION
- sns.scatterplot : full dataframe, target_name, feature_names
- x=0 **y-intercept**

### Exo 1
- **np.ravel**
- **MSE** different from **MAE** different from **SSR** (Sum of Squared Errors)
- MAE mean absolute error : 

		errors = np.ravel	(true_values) - np.ravel	(predictions)
    	return np.mean(np.abs(errors))

### Linear regression using scikit-learn
* linear_regression.fit(data, target), .coef_[0], .intercept_
* np.linspace(data.min(), data.max(), num=300)
* type(data[feature_names]) -> Series, type(data[[feature_names]]) -> Data Frame
* model_error = mean_squared_error(target, inferred_body_mass)
* mean_absolute_error : The mean absolute error is more intuitive since it provides an error in the same unit as the one of the target.

### Quizz
- an array of shape (1,) and a number 

## MODELING NON-LINEAR FEATURES-TARGET RELATIONSHIPS
### Exercise 02
full_data = pd.DataFrame({"data": data, "target": target})
_ = sns.scatterplot(data=full_data, x="data", y="target", color="black",
                    alpha=0.5)
plt.plot(data_range, data_predicted)

- In scikit-learn, by convention data (also called X in the scikit-learn documentation) should be a 2D matrix of shape (n_samples, n_features). If data is a 1D vector, you need to reshape it into a matrix with a single column if the vector represents a feature or a single row if the vector represents a sample.

### Linear regression for a non-linear features-target relationship
#### Reshape
non-linear feature engineering step
data = data.reshape((-1, 1))

#### 3 methods
model, more features or kernel

- choose a model that can natively deal with non-linearity,
- engineer a richer set of features by including expert knowledge which can be directly used by a simple linear model, or
- use a "kernel" to have a locally-based decision function instead of a global linear decision function.

##### DecisionTreeRegressor
- model `DecisionTreeRegressor`

##### Squared relationship, feature expansion
- we know that we have a **cubic and squared relationship** between data and target (because we generated the data).
- data_expanded = np.concatenate([data, data ** 2, data ** 3], axis=1)
- sklearn.preprocessing.PolynomialFeatures.

##### Kernels
* kernel base for SVM  
* SVR(kernel="linear")  
* SVR(kernel="poly", degree=3)
* Then, it can learn a prediction function that computes **non-linear interaction** between samples for which we want to make a prediction and selected samples from the training set.

##### Kernel vs feature expansion
- Kernel methods such as SVR are very efficient for small to medium datasets.
- For larger datasets with n_samples >> 10_000, it is often computationally more efficient to perform explicit feature expansion using PolynomialFeatures or other non-linear transformers from scikit-learn such as KBinsDiscretizer or Nystroem.

### Exercise 3
* target *= 100
* from sklearn.metrics import SCORERS
* sorted(SCORERS.keys())
* cv = cross_validate(model, data, target, scoring="neg_mean_absolute_error", return_estimator = True)
* ax = df.plot.box()

### Quizz
* Higher dimension than 2
* coef_ : array of shape (n_features,) or (n_targets, n_features)
* intercept_ : float or array of shape (n_targets,)

----

## REGULARIZATION IN LINEAR MODEL

> simpler, n_features, n_samples, overfit, underfit, reg. alpha, C, towards zero, low variance and high bias, constrain, class membership, boundary, feature selection method or reg., uninformative features, ridge, logisticRegression, ridgeCV and best trade off, penalized weights, high and low dispersion, pulling coef to zero if training error, if not the same, polynomial -> scaling -> ridgeCV

### Video
#### Linear models vs dec. trees
- goal : reduce overfitting in linear
- **simpler** than decision trees, overfit less

#### Overfit and underfitting
- underfit if n features << (< 10 features) or problem not linearly separable
- overfit if **n_features >> n samples**
- **feature eng.** or genomics, **natural n features >>**
- many **uninformative features**, ex. owner birth. surrious correlation. non zero weight

#### Methods for features
- **automated feature selection : stat. analysis.** features not predictive
- feature selection methods, alt. : **regularization**

#### Ridge Regression
- ridge regression Ridge, **alpha** (tuned) controls strength of the reg.
- ridge reg. **pulls coefs towards 0**
- if a coef for a given feature large and reduces training error. allowed to stay large by ridge 
- **if not reducing training error, pull it towards zero**
- **strength** of that effect. find which value of alpha
- **use Ridge** instead of LinearRegression and tune alpha
- alpha = 0 => LinearRegression

#### Example with 5 data points
- 5 training points, alpha 0, straight line, training at random, set small not representative, overfit if noisy
- pick 5 other training data points, cross validation. resampling training set
- **high variance (sensitive), no bias** (free to find the best fit for given training set)

#### Alpha value
- reg. => lower slope, lower variance, **putting some bias, some constraints**
- alpha 0 : observe variance, alpha > 0 : best tradeoff slopes almost the same, **alpha >> : slope ~ 0 (underfitting, ignore the data)**
- find the best trade off

#### RidgeCV
- gridSearchCV : positive quantity
- best_parameters_ => best value of alpha
- **RidgeCV** as fast as Ridge model : internal cross validation very efficient,** model.alpha_**

#### LogisticRegression and C
- **LogisticRegression(C=1)** (reg. by default)
- High C value => opposite of alpha => weaker reg., Region of features, **proba class membership 0.5 will be larger, not very confident**
- Small C value => strong reg, region smaller
- High C Value : Data points that orient boundary close to boundary membership
- **Small C value : More data points influence**

#### Home messages
- overfit if **n features >> n samples** and uninformative features
- **uninformative : correlated to target by chance, if not reg. send large coefs to noisy features**
- pull coefs towards 0
- **alpha and C parameters**

### Quizz
(...)

Regularization makes the linear models more constraints and can augment underfitting rather than reduce it. **If the problem is not linearly separable, one should instead try to engineer new predictive features as we will explain later in this module**.

Fitting linear models that are **robust to outliers** is a complex issue that cannot be solved by simple regularization alone. Please refer to the scikit-learn documentation **robust regression** if you are interested.

### Regularization of linear regression model
#### Polynomial
- We showed that one can use the PolynomialFeatures transformer to create additional features encoding non-linear interactions between features.

        linear_regression = make_pipeline(PolynomialFeatures(degree=2),
                                  LinearRegression())

- training error << test error

#### Create data frame
    feature_names = model_first_fold[0].get_feature_names(
    input_features=data.columns)
    coefs = [est[-1].coef_ for est in cv_results["estimator"]]
    weights_linear_regression = pd.DataFrame(coefs, columns=feature_names)

#### Use Ridge
    ridge = make_pipeline(PolynomialFeatures(degree=2),
                      Ridge(alpha=100))

    weights_ridge.plot.box(color=color, vert=False, figsize=(6, 16))
    _ = plt.title("Ridge weights")

- **magnitude of the weights shrunk towards zero**

#### Scale
- Have similar magnitude
- If similar dispersions, same reg. strength
- If two features as important and different data dispersion, if dispersion << weights boosted, if dispersion >> weights reduced
- Forces weights to be closer
- Rescaled data => easier to find optimal reg. param.

> As a side note, some solvers based on gradient computation are expecting such rescaled data. Unscaled data will be detrimental when computing the optimal weights. Therefore, when working with a linear model and numerical data, it is generally good practice to scale the data.

    ridge = make_pipeline(PolynomialFeatures(degree=2), StandardScaler(),
                      Ridge(alpha=0.5))

#### Fine tune
- This testing set should be <> from the out-of-sample testing set that we used to evaluate our model

        cv_results = cross_validate(ridge, data, target,
                            cv=cv, scoring="neg_mean_squared_error",
                            return_train_score=True,
                            return_estimator=True, n_jobs=-1)

- .cv_values_, .alpha_
- Optimizing alpha

        mse_alphas = [est[-1].cv_values_.mean(axis=0)
              for est in cv_results["estimator"]]
        cv_alphas = pd.DataFrame(mse_alphas, columns=alphas)

#### Plot
    cv_alphas.mean(axis=0).plot(marker="+")
    plt.ylabel("Mean squared error\n (lower is better)")
    plt.xlabel("alpha")
    _ = plt.title("Error obtained by cross-validation")

----

## LINER MODEL FOR CLASSIFICATION

### Linear model for classification
```
set_index, loc[], reset_index
```
- Culmen length : proba close to 1 (via hist)
- Decision function with proba 0.5
- penalty none

### Exercise M4.05
- penalty l2, C
- C strong, weak reg.
- StandardScaler()
- when weights for one var. 0, then perpendicular

### Beyond linear separation in classification
- make_moons, make_gaussian_quantiles
- SVC Linear
- augmengting features (feature expansion) or kernel
- kernel radial basis function (RBF)
- beware not training set, test set with cross validation

----

## WRAP UP

### Notes
- coefs.describe() pour voir le std

### Questions
- simpleimputer après standardscaler ?
- n_jobs ?
- tailles de tableaux différentes dans coef ?

----
## TAKE AWAY
- scale the input features approximately to the same dynamic range;
- reg. par. mist be fine tuned
- if not linear, feature engineering in order to avoid underfitting