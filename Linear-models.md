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
* scatterplot : en x et y, accepte les data frames, pas les series
* type(data[feature_names]) -> Series, type(data[[feature_names]]) -> Data Frame
* model_error = mean_squared_error(target, inferred_body_mass)
* mean_absolute_error : The mean absolute error is more intuitive since it provides an error in the same unit as the one of the target.

### Quizz
- an array of shape (1,) and a number 
