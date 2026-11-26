# House Price Prediction Using Machine Learning

**Subject:** Artificial Intelligence Applications (AIA)  
**Project:** House Price Prediction  
**Student:** ____________________  
**Roll Number:** ____________________

## 1. Introduction
I developed a supervised machine learning project to estimate residential house sale prices from property characteristics. Since the target is a continuous numerical value, this is a regression problem.

## 2. Dataset
The project includes a complete, reproducible educational housing dataset at `data/house_prices.csv`. It contains 2500 unique records and 11 input features. The target is `SalePrice_INR`. The dataset is simulated for this assignment demonstration and is not an official Kaggle download. Its generated values represent plausible relationships between house size, age, quality, location and sale price.

## 3. Data analysis and preprocessing
I inspected data types, summary statistics, missing values, duplicate rows, target distribution and feature correlations. I removed 8 duplicate rows. Numeric missing values are filled using median imputation, while categorical missing values are filled using the most frequent category. Categorical features are converted using one-hot encoding and numeric features are standardized. Preprocessing is fitted on the training data through a pipeline to avoid data leakage.

## 4. Model selection
I compared Linear Regression, Random Forest, Gradient Boosting and Extra Trees. Linear Regression provides a baseline. The tree ensemble methods can learn nonlinear relationships and interactions among area, quality, age, property type and location.

## 5. Training and testing
I used an 80:20 train-test split with `random_state=42`. The training set contains 2000 records and the test set contains 500 records.

## 6. Evaluation metrics
MAE measures average absolute error in INR. RMSE penalizes larger errors more strongly. R-squared measures the proportion of target variation explained by the model.

| Model | MAE (INR) | RMSE (INR) | R² |
|---|---:|---:|---:|
| Linear Regression | 582,515 | 733,048 | 0.7896 |
| Gradient Boosting | 614,436 | 779,214 | 0.7623 |
| Random Forest | 659,422 | 830,469 | 0.7300 |
| Extra Trees | 662,866 | 845,173 | 0.7204 |

The best model on the held-out test set is **Linear Regression**, with MAE INR 582,515, RMSE INR 733,048, and R² 0.7896. These are measured results from the included dataset and fixed test split.

## 7. Results and discussion
The model comparison shows which algorithm performs best on unseen test records. The actual-versus-predicted chart compares estimates with true test prices. Prediction errors remain because sale prices also depend on factors not represented in this compact educational dataset.

## 8. Conclusion
I completed the machine learning workflow, including dataset inspection, duplicate removal, missing-value handling, categorical encoding, scaling, train-test splitting, model training, comparison and evaluation. The selected model is saved in `models/` and evaluation outputs are saved in `outputs/`.

## 9. References
- Scikit-learn documentation: https://scikit-learn.org/stable/
- Pandas documentation: https://pandas.pydata.org/docs/
- Matplotlib documentation: https://matplotlib.org/stable/
