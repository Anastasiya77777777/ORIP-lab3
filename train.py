import argparse
import json
import os
import pickle
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_estimators', type=int, default=100)
    parser.add_argument('--max_depth', type=int, default=5)
    parser.add_argument('--random_state', type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv('data/dataset.csv')
    X = df.drop(columns=['target'])
    y = df['target']

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=args.random_state, stratify=y
    )

    mlflow.set_tracking_uri('http://127.0.0.1:5000')
    mlflow.set_experiment('lab1-classification')

    with mlflow.start_run(run_name=f'rf_n{args.n_estimators}_d{args.max_depth}'):
        mlflow.log_param('n_estimators', args.n_estimators)
        mlflow.log_param('max_depth', args.max_depth)
        mlflow.log_param('random_state', args.random_state)

        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=args.random_state,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        preds = model.predict(X_val)
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, average='macro')

        mlflow.log_metric('accuracy', acc)
        mlflow.log_metric('f1_macro', f1)

        # График важности признаков (для Скриншота №4)
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        plt.figure(figsize=(10, 6))
        plt.title("Feature Importances")
        plt.bar(range(len(importances)), importances[indices], align="center")
        plt.xticks(range(len(importances)), [f"f{i}" for i in indices], rotation=45)
        plt.tight_layout()
        plt.savefig("feature_importance.png")
        plt.close()
        mlflow.log_artifact("feature_importance.png")

        # Метрики в файл
        with open('metrics.json', 'w') as f:
            json.dump({'accuracy': acc, 'f1_macro': f1}, f)
        mlflow.log_artifact('metrics.json')

        # Сохраняем модель в формате MLflow (создаёт папку с файлом MLmodel)
        model_path = "random_forest_model"
        mlflow.sklearn.save_model(
            sk_model=model,
            path=model_path,
            skops_trusted_types=['sklearn.tree._tree.Tree'],
        )
        
        # Логируем папку с моделью как артефакт
        mlflow.log_artifact(model_path, artifact_path="")

        print(f'Run finished: accuracy={acc:.4f}, f1_macro={f1:.4f}')


if __name__ == '__main__':
    main()