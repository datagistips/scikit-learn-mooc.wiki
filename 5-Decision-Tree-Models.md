## MODULE OVERVIEW
- reg. and classif

## INTUITIONS ON TREE BASED MODELS
- random forests, gradient boosting trees, best performing when tabular
- impact of the tree depth
- dec. tree, have second var. after the first, hierarchical structure
- leaf node = final nodes, split nodes, group nodes, root node
- value of threshold ?

### classif. trees
- two subsets, partitioned
- predict class proba not 1 because overlapping, count, divide by total on the left
- hor. splits, vert. splits
- entropy : how good the split is, maximize the evolution of entropy

### reg. trees
- vert. split, on the left, Y avg value, same on right
- step function, constant piece wise, approximating curvy shape
- lin. model : can not be curvy
- new threshold values, 2 add. subgroups
- split left, split right, split => leaf nodes
- starting to approximate curvy shape

### tree depth and overfitting
- 1 : training error large and testing error large
- 2 : avg distance : test error and train error almost the same
- 3 : overfit : one training data point = one leaf node
- fits the noise of the train data. test error avg distrance larger
- tune max_depth or max_leaf_nodes

### Home messages
- Sequence of simple decision rules
- one feature and one thresh at a time
- measures : proba : fraction if class, avg distance if reg
- no scaling required, if features factor of 10, thresh factor of 10, temp. different units, scales
- too coarse dec. trees, even for best depth. Not good individually
- ensemble of models : RF and Gradient Boosting

### Quizz
#### Q1
- Reg. : predict mean value of train at a leaf, Class : majority class of the train at a leaf
- Target variables need so no clustering

#### Q2
- two non overlapping subsets. One feature at a time.

#### Q3
- Limit the depth limits complexity, shallow trees / deep trees
- set max leaf nodes of min nb of samples in a given leaf node before new split
- if most decision trees, always binary dec.
- the leaf nodes store the avg value of data points or relative class frequencies of data points

## DECISION TREE IN CLASSIFICATION
### Build a classification decision tree
- Logistic : lines not perpendicular. Combination
- Dec. trees : non-parametric models: they are not controlled by a mathematical decision function and do not have weights or intercept to be optimized.
- split based on culmen depth, minimizes the class diversities
- tree.predict([[0, 15]]), tree.predict([[0, 17]])
- predicts the most represented class
- depth 1 not sufficient

### Quizz
- Rien

----
## DECISION TREE FOR REGRESSION

### Decision tree for regression
- non reg. OK it fits
- dec. tree non parametric. they do not make assumptions about the way data is **distributed**, noes not have an **a priori** distribution
- piece wise constant
- prediction values are two constants. mean values of partitions
- increase depth => increase partitions

### Exo
- extrapolate, decision tree can only interpolate

----
## HYPERPARAMETERS
### Importance of decision tree hyperparameters on generalization
- max_depth, shallow, deep, model more expressive
- some partitions only correct for outliers (noisy samples)
- complexity of the tree, no guarantee symmetric, optimal performance growing some branches
- left branch continues to grow with bigger max_depth. no split on right branch. left branch : feature #1. right branch : feature #0
- min_samples_leaf, min_samples_split, max_leaf_nodes, min_impurity_decrease. min_samples_leaf 60 (node having at least 60 samples). 

### Quizz
- In case of overfitting, one needs to reduce the depth of the tree or stop the tree to grow.
- Choose max_depth : maximize the score on a validation set with a cross-validation, with a grid-search for instance

----

## Wrap up
- From the code shown above, optimized decision tree give an R² of ~0.7 in average while the logistic regression gave an average of ~0.72.
