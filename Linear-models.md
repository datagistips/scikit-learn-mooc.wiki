## Overview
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
- Commment savoir si non séparable linéairement ?
- Comment comparer les performances de régressions par rapport à arbres de décision, etc... pour classification ?

## Quizz
- **Ridge** regression is a regularized version of traditional linear regression.

## Linear regression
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

## Modeling non-linear features-target relationships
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

