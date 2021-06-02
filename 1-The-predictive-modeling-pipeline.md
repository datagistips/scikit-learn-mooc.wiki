# TABULAR DATA EXPLORATION

```
shape
```
- row = "record", "instance", or "observation".  
- Column = "feature", "variable", "attribute", or "covariate".  
- `.shape` pour le nb de lignes et le nb de colonnes  
- nb features = nb col - 1  

### Visualise
```
hist, value_counts, crosstab, pairplot, scatterplot
```
- `adult_census.hist(figsize = (20, 14))` pour les valeurs numériques  
- `adult_census['sex'].value_counts`  
- `crosstab` between education and education-num  
- `scatterplot`  
- limites : `plt.axvline` et `plt.axhline`  
- decision tree models  
> ? imbalanced -> new techniques

### Redundance, correlation and non linearity
> How to measure, correlation, colinearity ?

- having **redundant** (or highly correlated) columns can be a problem for some machine learning algorithms;  
- contrary to decision tree, linear models can only capture **linear interaction**, so be aware of non-linear relationships in your data.

----

# FIRST MODEL


```
fit, predict, score, KNeighborsClassifier, model.__class__.__name__
```
- .fit(X, y)/.predict(X)/.score(X, y);  
- data = adult_census.drop(columns=[target_name, ])  
- data & target : 2 dataframes  
- `KNeighborsClassifier`  

### Etapes
- `model.fit(data, target)`  
- `model.predict(samples)`  
- `model.score(data_test, target_test)`  
- Nom du modèle : `model.__class__.__name__`

#### Score
`(target == target_predicted).mean()`  
`accuracy = model.score(data_test, target_test)`  

statistical performance = predictive performance = generalization performance

----

# WORKING WITH NUMERICAL DATA

```
dtypes, unique, describe, train_test_split
```

- data = X, target = Y  
- numerical data  
- `dtypes`  
- `data.dtypes.unique()`  
- `data["age"].describe()`  
- `data_train, data_test, target_train, target_test = train_test_split(data_numeric, target, random_state=42, test_size=0.25)`  

### Linear model
- In short, linear models find a set of weights to combine features linearly and predict the target. For instance, the model can come up with a rule such as:

> if 0.1 * age + 3.3 * hours-per-week - 15.1 > 0, predict high-income
otherwise predict low-income

----

# PREPROCESSING

- knn and normalized

- log regression, gradient descent, scaling  
- decision trees no scaling

### Scaling
```
StandardScaler, .mean_, .scale_, fit, transform, fit_transform
```

> Scaling makes training faster

- `StandardScaler`  
- they all have a 0-mean and a unit standard deviation.  
- `fit(argument = data)`  
- `mean_` and `scale_` : learned from data  
- transform ~ predict  
- `fit_transform`

### Pipelines
```
make_pipeline, model.named_steps
```
- `make_pipeline`  
- `model = make_pipeline(StandardScaler(), LogisticRegression())`  
- `model.named_steps`

### Cross validation
```
cross_validate
```
- repeat fit / score prediction  
- K times, K-1, 1 partition to score  
- One model at each pass
- `cv_result = cross_validate(model, data_numeric, target, cv=5)`

Dictionary :

- time to train
- time to predict
- score

? Note that by default the cross_validate function discards the 5 models that were trained on the different overlapping subset of the dataset. 

### Generalization performance
```
sd
```
Estimate approximately the generalization performance of a model that would have been trained to the full training set, along with **an estimate of the variability** (uncertainty on the generalization accuracy).

- `sd` =  uncertainty of our model statistical performance

- whether one is better than the other
- whether the statistical performance differences are within the uncertainty.

----

# ENCODING OF CATEGORICAL VARIABLES

```
value_counts, sort_index, OrdinalEncoder, .categories_, OneHotEncoder, encoder.get_feature_names
education_encoded = pd.DataFrame(education_encoded, columns=feature_names)
```
### OrdinalEncoder
- `sort_index` : data["native-country"].value_counts().sort_index()
- `Selector` = `make_column_selector` : pour avoir que les object
- `OrdinalEncoder`
- `encoder.categories_`
- assumes that values are ordered
- S M L XL : pass `categories`, to order them

### OneHotEncoder (à revoir)
- `sparse` matrices
- `feature_names` = `encoder.get_feature_names`
- `education_encoded = pd.DataFrame(education_encoded, columns=feature_names)`

## Linear and Tree based
Linear : `OneHotEncoder`, Tree based : `OrdinalEncoder`

### Ordering
> Linear models will be impacted by misordered categories while tree-based models will not be.
> Thus, in general OneHotEncoder is the encoding strategy used when the downstream models are linear models while OrdinalEncoder is used with tree-based models.

> You still can use an OrdinalEncoder with linear models but you need to be sure that:
> the original categories (before encoding) have an **ordering**;
> the encoded categories **follow the same ordering** than the original categories.

> Also, there is no need to use an OneHotEncoder even if the original categories do not have an given order with tree-based model

### Few records and unknown
```
handle_unknown
```
> We see that the Holand-Netherlands category is occurring rarely. 
- list all the possible categories and provide it to the encoder via the keyword argument categories;
- use the parameter `handle_unknown`.

### Convergence and iterations
> Here, we need to increase the maximum number of iterations to obtain a fully converged LogisticRegression and silence a ConvergenceWarning.
> Contrary to the numerical features, no scaling (values are 0 or 1). In this case, increasing`max_iter` is the right thing to do.
- As you can see, this representation of the categorical variables is slightly more predictive of the revenue than the numerical variables that we used previously.

### Exercise
```
from sklearn.dummy import DummyClassifier

cv_results = cross_validate(DummyClassifier(strategy="most_frequent"),
                            data_categorical, target)
scores = cv_results["test_score"]
print("The mean cross-validation accuracy is: "
      f"{scores.mean():.3f} +/- {scores.std():.3f}")
```

### Exercise
```
make_column_selector -> selector
OneHotEncoder
OrdinalEncoder
OrdinalEncoder(handle_unknown="use_encoded_value",
                                          unknown_value=-1)
ColumnTransformer
LogisticRegression
HistGradientBoostingClassifier
```

----

# NUMERICAL AND CATEGORICAL TOGETHER

- numerical_columns_selector = selector(dtype_exclude=object)
- preprocessor
- categorical_preprocessor = OneHotEncoder(handle_unknown="ignore")
- numerical_preprocessor = StandardScaler()
- ColumnTransformer
- ColumnTransformer([
    ('one-hot-encoder', categorical_preprocessor, categorical_columns),
    ('standard-scaler', numerical_preprocessor, numerical_columns)])
> Linear models are nice because they are usually **cheap** to train, small to deploy, fast to predict and give a good baseline.


## HistGradientBoostingClassifier

#### Ordinal
For tree-based models, the handling of numerical and categorical variables is simpler than for linear models:

- we do not need to scale the numerical features
- using an ordinal encoding for the categorical variables is fine even if the encoding results in an arbitrary ordering

> ? remainder ? preprocessor = ColumnTransformer([
>    ('categorical', categorical_preprocessor, categorical_columns)],
>    remainder="passthrough")

OrdinalEncoder(handle_unknown="use_encoded_value",
                                          unknown_value=-1)

#### Gradient boosting trees
- HistGradientBoostingClassifier
- higher accuracies with the Gradient Boosting model. 
- when **the dataset has a large number of samples**
- limited number of informative features (e.g. less than 1000) 
- with a mix of numerical and categorical variables**.
- This explains why Gradient Boosted Machines are very popular among datascience practitioners who work with tabular data.
- arbitrary coding fine for HistGradientBoostingClassifier
- OneHotEncoder : longer because more more columns
- for the moment, OneHotEncoder with sparse False. When sparse : faster

#### Conclusion
- Scaling no effect
- robust enough
- no matter ordering

----

# NOTES

- convergence
- standard deviation to compare methods
- handle unknown : if category in test dataset unseen in train dataset

# ?
- sparse matrices : voir M1.04 05

----

# WRAP UP QUIZZ
wrapup-predictive_modeling_pipeline_questions

```
ames_housing.info()
ames_housing.describe()
```

## Improvement of a model
- (mean(score(M2)) - mean(score(M1))) > 3*sd(score(M2))