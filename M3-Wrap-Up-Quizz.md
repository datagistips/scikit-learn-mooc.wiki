```
mean and std
very different dynamic ranges, preprocessor better than without because values different range (g vs mm)
well structured and not so much noise, so nb neighbors low ok
nb neighbords too high : underfitting
```

- Let us consider that a model is significantly better than another if the its mean test score is better than the mean test score of the alternative by more than the standard deviation of its test score.
- For all those models, the mean test balanced_accuracy is above 0.92 while the best model is around 0.95 +/- 0.04.