# Falcon 9 | First-stage landing prediction

**Can mission characteristics help distinguish successful first-stage landings from other outcomes?** This project explores historical SpaceX launches using Python, SQL, geospatial analysis and supervised learning.

[Original report (PDF)](Data%20Science%20and%20Machine%20Learning%20Capstone%20Project%20-%20Alberto%20L%C3%B3pez%20Garc%C3%ADa.pdf) · [Revised benchmark](benchmark.py) · [Offline tests](test_benchmark.py)

## Results on 90 launches

**The selected SVM identified all 12 successful landings in the holdout but missed four of six negative cases.** Counting correct predictions alone gives 14/18 (77.8%). Giving both classes equal weight lowers the score to **66.7% balanced accuracy**, compared with 50% for always predicting the majority class.

| Actual outcome | Predicted 0 | Predicted 1 | Recall |
| --- | ---: | ---: | ---: |
| Class 0 | 2 | 4 | 33.3% |
| Class 1 | 0 | 12 | 100% |

### Model selection on the 72 training rows

| Classifier | Mean balanced accuracy | Fold SD |
| --- | ---: | ---: |
| **RBF SVM** | **83.5%** | 9.9 pp |
| Logistic regression | 81.5% | 11.1 pp |
| Decision tree | 81.3% | 9.6 pp |
| 5-nearest neighbors | 79.5% | 8.1 pp |
| Majority baseline | 50.0% | 0.0 pp |

The two-point lead over logistic regression is small relative to variation across folds. With only six negative examples in the holdout, one more correct negative would move balanced accuracy by 8.3 percentage points. The next check would be a chronological split with booster-level grouping to test generalization.

[Verified run and dataset checksum](https://github.com/albertoPhD/IBM-Data-Science-and-Machine-Learning-Capstone-Project/actions/runs/52352936888) · [Repeat the evaluation](https://github.com/albertoPhD/IBM-Data-Science-and-Machine-Learning-Capstone-Project/actions/workflows/evaluate.yml)

## What changed after the IBM capstone

The original coursework below documents the full analysis. In notebook 8, the scaler learned from all rows before the train/test split. That let information about the test set influence preprocessing. The original report preserves those historical results. Use the standalone benchmark for a fresh comparison.

| Decision | Revised evaluation |
| --- | --- |
| Input | One IBM table keeps features and labels on the same row. The target is the course-defined landing class. |
| Features | Payload mass, flight count, orbit, launch site, grid fins, legs and reuse. Outcome and landing pad are excluded. |
| Validation | A stratified 80/20 split with seed 42. Five training folds fit imputation, scaling and categorical encoding independently. |
| Comparison | Logistic regression, RBF SVM, decision tree and nearest neighbors compete against a majority baseline. |
| Selection | Highest mean validation balanced accuracy wins. Only the selected pipeline is scored on the holdout. |

Balanced accuracy gives each class equal weight. A majority-only classifier scores 0.50 when both classes are present. The script prints fold means and standard deviations, then the holdout score and confusion matrix. A false positive is a predicted success for a launch labeled 0.

## Run the benchmark

Use Python 3.11 in a fresh virtual environment. The tests use synthetic data and run offline once dependencies are installed.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py
```

The last command downloads [IBM’s prepared launch table](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-DS0321EN-SkillsNetwork/datasets/dataset_part_2.csv). To reuse a saved copy, run `python benchmark.py dataset_part_2.csv`. The pinned dependencies cover the benchmark and tests only.

## Explore the original coursework

| Stage | Notebooks |
| --- | --- |
| Collect | [API](1.%20Data%20Collection%20-%20Alberto%20L%C3%B3pez%20Garc%C3%ADa.ipynb) · [Web scraping](2.%20Data%20Collection%20with%20Web%20Scrapping%20-%20Alberto%20L%C3%B3pez%20Garc%C3%ADa.ipynb) |
| Prepare | [Data wrangling](3.%20Data%20wrangling%20-%20Alberto%20L%C3%B3pez%20Garc%C3%ADa.ipynb) |
| Explore | [SQL](4.%20EDA%20with%20SQL%20-%20Alberto%20L%C3%B3pez%20Garc%C3%ADa.ipynb) · [Visualization](5.%20EDA%20with%20Visualization%20-%20Alberto%20L%C3%B3pez%20Garc%C3%ADa.ipynb) |
| Interact | [Folium maps](6.%20Interactive%20Visual%20Analytics%20with%20Folium%20lab%20-%20Alberto%20L%C3%B3pez%20Garc%C3%ADa.ipynb) · [Dash dashboard](7.%20Interactive%20Dashboard%20with%20Ploty%20Dash%20-%20Alberto%20L%C3%B3pez%20Garc%C3%ADa.ipynb) |
| Model | [Original classification exercise](8.%20SpaceX%20Machine%20Learning%20Prediction%20-%20Alberto%20L%C3%B3pez%20Garc%C3%ADa.ipynb) |

## Limits of the evidence

A random split measures performance on similar historical missions. A booster can appear on both sides of the split, and launch practices change over time. To estimate performance on future launches, validate chronologically and check sensitivity to grouping by booster. The prepared course table also inherits any upstream data cleaning.

Course materials and datasets originate from the IBM Applied Data Science Capstone. The standalone evaluation and tests extend the original coursework.
