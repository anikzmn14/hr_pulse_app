import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
import joblib
import os

def train_model(data_path='data/HR.csv'):
    df = pd.read_csv(data_path)

    
    # Разделение на признаки и целевую переменную
    X = df.drop('left', axis=1)
    y = df['left']

    
    # Кодирование категориальных признаков
    label_encoders = {}
    categorical_cols = ['Department', 'salary']  
    
    for col in categorical_cols:
        if col in X.columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
            print(f"   {col}: {le.classes_}")

    feature_cols = X.columns.tolist()
    
    # Разделение на обучающую и тестовую выборки
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Обучение модели XGBoost
    model = XGBClassifier(
        n_estimators=300,
        max_depth=7,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='logloss'
    )
    
    model.fit(X_train, y_train)
    
    # Оценка качества
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    print(f"Точность на обучающей выборке: {train_score:.4f}")
    print(f"Точность на тестовой выборке: {test_score:.4f}")
    
    # Сохранение модели и
    os.makedirs('models', exist_ok=True)
    
    joblib.dump(model, 'models/xgb_model.pkl')
    joblib.dump(label_encoders, 'models/label_encoders.pkl')
    joblib.dump(feature_cols, 'models/feature_cols.pkl')
    
    print("\n Модель сохранена в models/xgb_model.pkl")
    print("Энкодеры сохранены в models/label_encoders.pkl")
    print("Список признаков сохранен в models/feature_cols.pkl")
    
    return model, label_encoders, feature_cols

if __name__ == "__main__":
    train_model()