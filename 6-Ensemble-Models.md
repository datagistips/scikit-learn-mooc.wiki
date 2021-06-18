## OVERVIEW
- Gradient Boosting and Bagging and Random Forests
### Bagging
- **Resampling Data Sets**, sampling with replacement. Preserve original training set size
- For each, decision tree. For one, **split** on X1, for other X0. Only one prediction error
- New data point, different classification, 3 prediction **votes**. Blue wins. Bagging strategy
- Hundreds of times and votes
- **Overfit individually**, but votes tend to be constant, because trained independently.
- sklearn. ensemble Bagging trees and Random Forests. BaggingClassifier, RandomForestClassifier. 
- Bagging classifier for LogisticRegression
### Bagging for regression
- Good for not linear models
- **Random variations** of the training sets
- For one, **average prediction** of ensemble models, much better
- **uncorrelated errors**
### Bagging vs RandomForests
- Any base model, specialised for dec. trees = Random Forests
- **RF = bagged randomized dec. trees**
- **Extra randomization** : at each split, a random subset of features => best split. Each split performing worse than the model for all features.
- intentionnally reduce the performance. **More uncorrelation**
### Boosting
- Fit many dec. trees. First model on full dataset. Underfitted model. 3 classif errors.
- Id. classif errors and give **large weights**. Other points with less weight
- Second model on the full but with weights derived from pred. errors.
- Split is different because of weights.
- A point badly classified. Much more weight on it
- The sum is quite good. Small models underfit individually
### Boosting for regression
- more **importance** on points badly classified
- fit a second model for only large weights
- combine models, again new weights
- **individual overfitting**
- approximating oscillations
-  progressively less underfitting
- **sequential correction** effect. expressiveness increasing
### Traditional Boosting vs Gradient Boosting
- mispredicted samples are **re-weighted**
- any base model that accepts **sample_weight**
- use of dec. trees faster, and not linear
- SVM has sample_weight slower. If you boost, overfitting
- **AdaBoost** regression or classifier not the best model. **Gradient Boosting with** or without Hist
- HistGradientBoostingClassifier
- Quantify the classification error/prediction error or training error f/ **loss function**
- Loss function quantifies the errors
- Each dec. tree will try to min. this error quantified by loss function, by predicting a neg. difference on those errors.
- Each base model **pred. negative errors of previous models**
> A voir
- **Gradient boosting limited to decision trees**
### Binned features
- Classic Gradient too slow for n_samples > 10 000
- Sorting values. N log N 
- Hist removes **sorting** procedures
- Num. features discretized (256 levels). Use **histogram** instead of sorting.
- n_samples ok, multi core implementation

### Take away
- **independently**, average : less overfitting
- very large models : **individual deep trees**
- a bit slow
- nice to train and efficient. not really careful on **hyperparameters**. Max_depth None. No need to tune
- Gradient Boosting : **sequentially**. Shallow trees. Models that correct the errors of previous ones. No overfitting by default.
- **Shallow** : because progressive expressivity by adding models that correct the errors of the previous ones, and faster
- Gradient Boosting > RF, but needs **hyperparameters**.
- Robust on **tabular data**. Fast to train if hist. **XGBoost, LightGBM**.

----
## INTUITIONS

### Introductory example to ensemble models¶
- Without searching for optimal **hyperparameters**, the overall statistical performance of the bagging regressor
- it gives a relatively good baseline with decent statistical performance without any parameter tuning.
- bootstrap : bagging and random-forest
- boosting : adaptive boosting and gradient-boosting.

----

# ENSEMBLE METHOD USING BOOTSTRAPPING

## Bagging
- "Bagging" stands for Bootstrap AGGregatING
- **bootstrap resampling** : with replacement, duplicated data points, same size as original data set
- 3 bootstrap resamples
- aggregating : feed input feature values
- less likely to overfit
- 100 trees, so smoother
- alpha in viz of n trees vs avg and uncertainty
- **Polynomial**
- **minmax** -> polynomial -> Ridge

		polynomial_regressor = make_pipeline(
		    MinMaxScaler(),
		    PolynomialFeatures(degree=4),
		    Ridge(alpha=1e-10),
		)

- bootstrapping procedure is a **generic tool of statistics** and is not limited to build ensemble of machine learning models

## Exo 1
- RandomizedSearchCV :
	- n_estimators
	- max_samples
	- max_features
	- base_estimator__max_depth
- **for bagging, hyperpar. not as important** as for single trees.

## Random Forests
- **Bagging : any regressor or classifier, RF : only dec. trees**
- **Inject additional random°** to **decorrelate** pred. errors of individual trees.
- Both :
	- **bootstrapping samples**
	- select **subset of features** at each node
- OrdinalEncoder **naive** and OK for dec. trees and RF
- **rare categories**, cross validation, only on validation : handle_unknown="use_encoded_value", unknown_value=-1, remainder = passtrough
- Preproc -> Dec. tree
- Preproc -> **Bagging(Dec. tree)** : better
- **RF: no base estimator because only tree**.
- RF > Bagged trees because of randomized selection of features and reduces overfitting
### Hyperpar.
- amount of randomness : **max_features**=0.5, if 1, then all
- **RandomForestRegressor : no feature subsampling**
- No max_features for RandomForestRegressor, RandomForestClassifier : **max_features=np.sqrt(n_features)**
- if too much rand, then **underfit**.
- too few : more **corr** of the pred. errors and **overfit**.
- **max_features also for BaggingClassifier and BaggingRegressor** : agnostic, random feature subsampling happens before fitting model

## Quizz
- RF also over features
- **RF : Resampling on features + samples at each node of the tree**

> For your information, it is possible to build bagged ensembles of trees with split thresholds that are selected completely at random. These models are named:

- ExtraTreesClassifier

- ExtraTreesRegressor

----

## ENSEMBLE BASED ON BOOSTING

### AdaBoost
- sample_weight : more weight to some samples. Misclass : 1, Wellclass : 0
- trust first classifier more than the second one
- weight the pred. of each learner
- different from bagging : never resample, just updating weights
- weights to samples, weights to learners (ensemble weights f(misclassified proportion))
- first classifier is the best
- good for machinery, but not the best : see gradient-boosting decision tree (GBDT)

### Exo
- validation_curve
- n_estimators
- plt.errorbar
- Too many est. detrimental

### GDBT
- instead of weights on samples, decision tree on residual errors of previous tree (hence gradient)
- predicts the error made by previous learner, and not the target

		y_pred_first_and_second_tree = (
		    y_pred_first_tree + tree_residuals.predict([[data_max]])[0]
		)

- more trees for the other samples
- RF and GDBT close results
- GDBT fast algo because uses shallow trees