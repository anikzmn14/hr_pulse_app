import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
import joblib
import os

def train_model(data_path='data/HR.csv'):
    df = pd.read_csv(data_path)

    X = df.drop('left', axis=1)
    y = df['left']

    salary_order = {'low': 0, 'medium': 1, 'high': 2}
    X['salary'] = X['salary'].map(salary_order)

    label_encoders = {}
    le_dept = LabelEncoder()
    X['Department'] = le_dept.fit_transform(X['Department'].astype(str))
    label_encoders['Department'] = le_dept

    label_encoders['salary'] = salary_order
    print(f"   Department: {le_dept.classes_}")
    print(f"   salary: {salary_order}")

    feature_cols = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"\nДисбаланс классов: scale_pos_weight = {scale_pos_weight:.2f}")

    model = XGBClassifier(
        n_estimators=500,      
        max_depth=4,               
        learning_rate=0.05,        
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,       
        gamma=0.1,                
        reg_alpha=0.05,          
        reg_lambda=1.5,            
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss',
        early_stopping_rounds=30,  
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )

    print(f"Оптимальное количество деревьев: {model.best_iteration}")

    # Оценка качества
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    print(f"Точность на обучающей выборке: {train_score:.4f}")
    print(f"Точность на тестовой выборке:  {test_score:.4f}")
    print(f"Разрыв train/test: {train_score - test_score:.4f}  (норма < 0.03)")

    # Кросс-валидация
    best_n = model.best_iteration if model.best_iteration else 100
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_aucs = []
    for fold_train_idx, fold_val_idx in skf.split(X, y):
        X_cv_train, X_cv_val = X.iloc[fold_train_idx], X.iloc[fold_val_idx]
        y_cv_train, y_cv_val = y.iloc[fold_train_idx], y.iloc[fold_val_idx]
        cv_clf = XGBClassifier(
            n_estimators=best_n, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            min_child_weight=5, gamma=0.1,
            reg_alpha=0.05, reg_lambda=1.5,
            scale_pos_weight=scale_pos_weight,
            random_state=42, eval_metric='logloss'
        )
        cv_clf.fit(X_cv_train, y_cv_train)
        preds = cv_clf.predict_proba(X_cv_val)[:, 1]
        cv_aucs.append(roc_auc_score(y_cv_val, preds))
    cv_arr = np.array(cv_aucs)
    print(f"ROC-AUC (5-fold CV): {cv_arr.mean():.4f} ± {cv_arr.std():.4f}")

    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/xgb_model.pkl')
    joblib.dump(label_encoders, 'models/label_encoders.pkl')
    joblib.dump(feature_cols, 'models/feature_cols.pkl')

    print("\nМодель сохранена в models/xgb_model.pkl")
    print("Энкодеры сохранены в models/label_encoders.pkl")
    print("Список признаков сохранен в models/feature_cols.pkl")

    return model, label_encoders, feature_cols

if __name__ == "__main__":
    train_model()
