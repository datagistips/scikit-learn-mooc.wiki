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