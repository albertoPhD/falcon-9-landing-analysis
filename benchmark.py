"""Compare Falcon 9 landing classifiers using a single IBM course table."""
import argparse

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SOURCE = (
    'https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/'
    'IBM-DS0321EN-SkillsNetwork/datasets/dataset_part_2.csv'
)
NUMERIC = ['PayloadMass', 'Flights']
CATEGORICAL = ['Orbit', 'LaunchSite', 'GridFins', 'Legs', 'Reused']
SEED = 42


def evaluate(frame):
    """Select a model by training CV and evaluate it once on held-out rows."""
    y = frame['Class']
    if y.isna().any() or set(y) != {0, 1} or y.value_counts().min() < 8:
        raise ValueError('Expected binary Class with at least eight rows per class')
    X = frame[NUMERIC + CATEGORICAL]
    train, test, labels, truth = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = {
        'Majority baseline': DummyClassifier(strategy='most_frequent'),
        'Logistic regression': LogisticRegression(max_iter=2000),
        'RBF SVM': SVC(),
        'Decision tree': DecisionTreeClassifier(max_depth=4, random_state=SEED),
        '5-nearest neighbors': KNeighborsClassifier(n_neighbors=5),
    }
    scores = {}
    pipelines = {}
    for name, model in models.items():
        features = ColumnTransformer([
            ('numeric', make_pipeline(SimpleImputer(strategy='median'),
                                      StandardScaler()), NUMERIC),
            ('category', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL),
        ])
        pipeline = make_pipeline(features, model)
        pipelines[name] = pipeline
        values = cross_val_score(pipeline, train, labels, cv=folds,
                                 scoring='balanced_accuracy', error_score='raise')
        scores[name] = values.mean()
        print(f'{name:24} CV {values.mean():.3f}  SD {values.std():.3f}')

    winner = max(scores, key=scores.get)
    predictions = pipelines[winner].fit(train, labels).predict(test)
    score = balanced_accuracy_score(truth, predictions)
    matrix = confusion_matrix(truth, predictions, labels=[0, 1])
    print(f'Holdout (n={len(test)}): {winner}, balanced accuracy {score:.3f}')
    print('Rows = actual, columns = predicted, order = [0, 1]')
    print(matrix)
    return winner, score, matrix


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='?', default=SOURCE, help='Local IBM dataset_part_2.csv or URL')
    evaluate(pd.read_csv(parser.parse_args().csv))
