# Food Category Classification

Predicting the USDA food category of a food from its name or nutrients, comparing three classifiers.

CS 460 (Machine Learning), Bellevue College, Fall 2026
## What it is

Three supervised models predict which of 10 USDA food categories a food belongs to. I built ID3 decision trees from scratch, and used k-nearest neighbors and Naive Bayes from scikit-learn, to compare how each kind of learning handles the same data. The work supports a meal-planner project, where a tree can explain a classification, k-NN suggests ingredient substitutions, and Naive Bayes guesses a category from a food name.

## Headline results (single evaluation on the held-out test set)

| Model | Input | Test accuracy |
|---|---|---|
| Majority-class baseline | none | 13.6% |
| ID3 decision tree (from scratch, max depth 5) | nutrients | 85.1% |
| k-nearest neighbors (k = 5, Manhattan distance) | normalized nutrients | 91.1% |
| **Naive Bayes (Laplace smoothing 0.1)** | **food name** | **93.9%** |

- The decision tree reaches 96.6% on training data against 85.1% on test, which shows overfitting at greater depth.
- Hyperparameters (depth, k, distance metric, smoothing) were chosen on validation data only.

## Method

1. **Cleaning:** 40,000-row nutrition dataset reduced to 8,964 usable records: removed 2,024 rows with missing values and 14 with impossible values, converted 544 calorie entries from kJ to kcal.
2. **Split:** 60% train, 20% validation, 20% test.
3. **ID3 from scratch:** entropy and information gain, tree stored as nested dictionaries, drawn with Graphviz.
4. **k-NN:** min-max normalization fitted on training data only.
5. **Naive Bayes:** `CountVectorizer` and `MultinomialNB` over food names.
6. **Evaluation:** retrained on train plus validation, tested once, then compared the errors shared by the three models.

## Files

| File | What it is |
|---|---|
| `Pinzon_Vyany_Assignment2.ipynb` | Full notebook with explanations, code, and results |
| `assets/comprehensive_foods_usda.csv` | Dataset |
| `images/` | Model diagrams and result plots (tree, k-NN, accuracy) |

## How to run

```
pip install pandas numpy matplotlib scikit-learn graphviz
jupyter lab
```

Open the notebook and choose **Kernel → Restart & Run All**. Graphviz also needs the system program installed (`brew install graphviz` on macOS) to draw the tree.

## Data

`comprehensive_foods_usda.csv`: nutrition data for USDA foods. [[Add the source link and license here.](https://www.kaggle.com/datasets/ahsanneural/global-food-and-nutrition-database-2026)]
