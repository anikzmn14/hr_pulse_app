import pytest
import pandas as pd
import numpy as np
import joblib
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    recall_score, precision_score, f1_score,
    roc_auc_score, confusion_matrix
)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "data", "HR.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")

sys.path.insert(0, BASE_DIR)


@pytest.fixture(scope="session")
def df():
    return pd.read_csv(DATA_PATH)


@pytest.fixture(scope="session")
def model_artifacts():
    model          = joblib.load(os.path.join(MODELS_DIR, "xgb_model.pkl"))
    label_encoders = joblib.load(os.path.join(MODELS_DIR, "label_encoders.pkl"))
    feature_cols   = joblib.load(os.path.join(MODELS_DIR, "feature_cols.pkl"))
    return model, label_encoders, feature_cols


@pytest.fixture(scope="session")
def feature_ranges():
    path = os.path.join(MODELS_DIR, "feature_ranges.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return {}


@pytest.fixture(scope="session")
def prepared_data(df, model_artifacts):

    model, label_encoders, feature_cols = model_artifacts

    X = df.drop("left", axis=1).copy()
    y = df["left"]

    X["Department"] = label_encoders["Department"].transform(
        X["Department"].astype(str)
    )
    salary_map = label_encoders["salary"]
    if isinstance(salary_map, dict):
        X["salary"] = X["salary"].map(salary_map)
    else:
        X["salary"] = salary_map.transform(X["salary"].astype(str))

    X_train, X_test, y_train, y_test = train_test_split(
        X[feature_cols], y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


@pytest.fixture(scope="session")
def flask_client():
    os.chdir(BASE_DIR)
    import app as app_module
    app_module.load_model()
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as client:
        yield client



class TestData:

    def test_file_exists(self):
        assert os.path.exists(DATA_PATH), "Файл HR.csv не найден"

    def test_expected_columns(self, df):
        expected = {
            "satisfaction_level", "last_evaluation", "number_project",
            "average_montly_hours", "time_spend_company", "Work_accident",
            "left", "promotion_last_5years", "Department", "salary"
        }
        missing = expected - set(df.columns)
        assert not missing, f"Отсутствуют колонки: {missing}"

    def test_no_nulls(self, df):
        nulls = df.isnull().sum()
        assert nulls.sum() == 0, f"Найдены пустые значения:\n{nulls[nulls > 0]}"

    def test_target_class_balance(self, df):
        left_ratio = df["left"].mean()
        assert 0.1 <= left_ratio <= 0.5, (
            f"Дисбаланс классов: доля ушедших = {left_ratio:.2%}. "
            "Должно быть 10–50%."
        )

    def test_satisfaction_range(self, df):
        bad = df[~df["satisfaction_level"].between(0, 1)]
        assert bad.empty, f"satisfaction_level выходит за [0,1]:\n{bad.head()}"

    def test_last_evaluation_range(self, df):
        bad = df[~df["last_evaluation"].between(0, 1)]
        assert bad.empty, f"last_evaluation выходит за [0,1]:\n{bad.head()}"

    def test_salary_valid_values(self, df):
        valid   = {"low", "medium", "high"}
        invalid = set(df["salary"].unique()) - valid
        assert not invalid, f"Недопустимые значения salary: {invalid}"

    def test_hours_reasonable(self, df):
        bad = df[~df["average_montly_hours"].between(50, 400)]
        assert bad.empty, (
            f"average_montly_hours вне диапазона [50,400]:\n{bad.head()}"
        )

    def test_no_duplicate_rows(self, df):
        n_dups = df.duplicated().sum()
        assert n_dups < len(df) * 0.01, (
            f"Слишком много дублей: {n_dups} ({n_dups/len(df):.1%})"
        )


class TestEncoding:

    def test_salary_is_dict(self, model_artifacts):
        """salary хранится как словарь, не LabelEncoder."""
        _, label_encoders, _ = model_artifacts
        salary_map = label_encoders["salary"]
        assert isinstance(salary_map, dict), (
            f"salary должен быть dict, получен {type(salary_map)}"
        )

    def test_salary_encoding_order(self, model_artifacts):
        """Порядок: low=0 < medium=1 < high=2."""
        _, label_encoders, _ = model_artifacts
        salary_map = label_encoders["salary"]
        assert isinstance(salary_map, dict), "salary должен быть dict"
        assert salary_map["low"] < salary_map["medium"] < salary_map["high"], (
            f"Неверный порядок кодирования salary: {salary_map}. "
            "Ожидается low < medium < high."
        )

    def test_salary_all_keys_present(self, model_artifacts):
        """В словаре salary должны быть все три уровня."""
        _, label_encoders, _ = model_artifacts
        salary_map = label_encoders["salary"]
        assert set(salary_map.keys()) == {"low", "medium", "high"}, (
            f"Неполный набор ключей salary: {set(salary_map.keys())}"
        )

    def test_department_all_classes_present(self, df, model_artifacts):
        """Все отделы из датасета должны быть в энкодере."""
        _, label_encoders, _ = model_artifacts
        le           = label_encoders["Department"]
        df_depts     = set(df["Department"].unique())
        encoded_depts = set(le.classes_)
        assert df_depts == encoded_depts, (
            f"Несоответствие отделов. В данных: {df_depts}, "
            f"в энкодере: {encoded_depts}"
        )

    def test_feature_ranges_saved(self):
        """Файл feature_ranges.pkl должен существовать после обучения."""
        path = os.path.join(MODELS_DIR, "feature_ranges.pkl")
        assert os.path.exists(path), (
            "models/feature_ranges.pkl не найден. "
            "Переобучите модель через train_model.py."
        )

    def test_feature_ranges_cover_all_features(self, model_artifacts, feature_ranges):
        """Границы должны быть сохранены для всех признаков."""
        _, _, feature_cols = model_artifacts
        if not feature_ranges:
            pytest.skip("feature_ranges.pkl не найден")
        missing = set(feature_cols) - set(feature_ranges.keys())
        assert not missing, f"Нет границ для признаков: {missing}"


class TestModelQuality:

    def test_test_accuracy(self, model_artifacts, prepared_data):
        model, _, _ = model_artifacts
        _, X_test, _, y_test = prepared_data
        score = model.score(X_test, y_test)
        print(f"\nTest accuracy: {score:.4f}")
        assert score >= 0.95, f"Точность на тесте слишком низкая: {score:.4f}"

    def test_overfitting(self, model_artifacts, prepared_data):
        """Train/test разрыв > 3% — признак переобучения."""
        model, _, _ = model_artifacts
        X_train, X_test, y_train, y_test = prepared_data
        train_score = model.score(X_train, y_train)
        test_score  = model.score(X_test,  y_test)
        gap = train_score - test_score
        print(f"\nTrain: {train_score:.4f}, Test: {test_score:.4f}, Gap: {gap:.4f}")
        assert gap < 0.03, (
            f"ПЕРЕОБУЧЕНИЕ: train={train_score:.4f}, test={test_score:.4f}, "
            f"разрыв={gap:.4f} (>3%)."
        )

    def test_recall_for_leavers(self, model_artifacts, prepared_data):
        """Recall по классу 1 (ушедшие) — важнее всего для HR."""
        model, _, _ = model_artifacts
        _, X_test, _, y_test = prepared_data
        y_pred = model.predict(X_test)
        recall = recall_score(y_test, y_pred)
        print(f"\nRecall (leavers): {recall:.4f}")
        assert recall >= 0.85, (
            f"Recall по ушедшим слишком низкий: {recall:.4f}. "
            "Модель пропускает сотрудников с риском ухода."
        )

    def test_precision_for_leavers(self, model_artifacts, prepared_data):
        model, _, _ = model_artifacts
        _, X_test, _, y_test = prepared_data
        y_pred    = model.predict(X_test)
        precision = precision_score(y_test, y_pred)
        print(f"\nPrecision (leavers): {precision:.4f}")
        assert precision >= 0.85, (
            f"Precision слишком низкий: {precision:.4f}. Много ложных тревог."
        )

    def test_f1_score(self, model_artifacts, prepared_data):
        model, _, _ = model_artifacts
        _, X_test, _, y_test = prepared_data
        y_pred = model.predict(X_test)
        f1     = f1_score(y_test, y_pred)
        print(f"\nF1 score: {f1:.4f}")
        assert f1 >= 0.88, f"F1 score слишком низкий: {f1:.4f}"

    def test_roc_auc(self, model_artifacts, prepared_data):
        model, _, _ = model_artifacts
        _, X_test, _, y_test = prepared_data
        y_proba = model.predict_proba(X_test)[:, 1]
        auc     = roc_auc_score(y_test, y_proba)
        print(f"\nROC-AUC: {auc:.4f}")
        assert auc >= 0.97, f"ROC-AUC слишком низкий: {auc:.4f}"

    def test_false_negatives_rate(self, model_artifacts, prepared_data):
        """FN (пропущенные уходы) должны быть < 15% от всех положительных."""
        model, _, _ = model_artifacts
        _, X_test, _, y_test = prepared_data
        y_pred              = model.predict(X_test)
        tn, fp, fn, tp      = confusion_matrix(y_test, y_pred).ravel()
        fn_rate             = fn / (fn + tp)
        print(f"\nCM: TN={tn}, FP={fp}, FN={fn}, TP={tp}, FN-rate={fn_rate:.4f}")
        assert fn_rate < 0.15, (
            f"Слишком много пропущенных уходов: FN={fn}, rate={fn_rate:.2%}"
        )

class TestPredictionLogic:
    """Модель должна делать логичные предсказания на конкретных сценариях."""

    def _encode_salary(self, label_encoders: dict, value: str) -> int:
        salary_map = label_encoders["salary"]
        assert isinstance(salary_map, dict), "salary должен быть dict"
        return salary_map[value]

    def _make_input(self, label_encoders: dict, feature_cols: list,
                    feature_ranges: dict = None, **kwargs) -> pd.DataFrame:

        base = {
            "satisfaction_level":    0.7,
            "last_evaluation":       0.7,
            "number_project":        4,
            "average_montly_hours":  180,
            "time_spend_company":    3,
            "Work_accident":         0,
            "promotion_last_5years": 0,
            "Department": int(
                label_encoders["Department"].transform(["sales"])[0]
            ),
            "salary": self._encode_salary(label_encoders, "medium"),
        }
        base.update(kwargs)

        df_in = pd.DataFrame([base])


        if feature_ranges:
            for col in feature_cols:
                if col in feature_ranges and col in df_in.columns:
                    df_in[col] = df_in[col].clip(
                        feature_ranges[col]["min"],
                        feature_ranges[col]["max"]
                    )

        return df_in[feature_cols]

    def test_happy_employee_low_risk(self, model_artifacts, feature_ranges):
        """Довольный сотрудник = низкий риск."""
        model, le, fc = model_artifacts
        df_in = self._make_input(le, fc, feature_ranges,
            satisfaction_level=0.9,
            last_evaluation=0.85,
            average_montly_hours=160,
            promotion_last_5years=1,
            time_spend_company=3,
        )
        prob = model.predict_proba(df_in)[0][1]
        print(f"\nHappy employee prob: {prob:.4f}")
        assert prob < 0.30, (
            f"Довольный сотрудник получил высокий риск: {prob:.2%}"
        )

    def test_unhappy_overworked_high_risk(self, model_artifacts, feature_ranges):
        """Недовольный + переработки = высокий риск."""
        model, le, fc = model_artifacts
        df_in = self._make_input(le, fc, feature_ranges,
            satisfaction_level=0.15,
            last_evaluation=0.6,
            average_montly_hours=270,
            promotion_last_5years=0,
            time_spend_company=5,
        )
        prob = model.predict_proba(df_in)[0][1]
        print(f"\nUnhappy overworked prob: {prob:.4f}")
        assert prob > 0.50, (
            f"Недовольный перегруженный сотрудник получил низкий риск: {prob:.2%}"
        )

    def test_very_unhappy_long_tenure_high_risk(self, model_artifacts, feature_ranges):

        model, le, fc = model_artifacts
        df_in = self._make_input(le, fc, feature_ranges,
            satisfaction_level=0.20,
            last_evaluation=0.40,
            number_project=9,       
            average_montly_hours=210,
            time_spend_company=9,  
            Work_accident=1,
            promotion_last_5years=0,
        )
        prob = model.predict_proba(df_in)[0][1]
        print(f"\nVery unhappy long-tenure prob: {prob:.4f}")
        assert prob > 0.40, (
            f"Сотрудник с satisfaction=0.20 и 9 проектами получил низкий риск: {prob:.2%}. "
            "Возможно, Work_accident=1 или стаж снижают риск в датасете — "
            "это известное ограничение модели."
        )

    def test_burnout_cluster_high_risk(self, model_artifacts, feature_ranges):
        """
        Кластер 'выгоревших': высокая оценка + много проектов + переработки
        + низкая удовлетворённость → высокий риск.
        """
        model, le, fc = model_artifacts
        df_in = self._make_input(le, fc, feature_ranges,
            satisfaction_level=0.11,
            last_evaluation=0.88,
            number_project=7,
            average_montly_hours=275,
            time_spend_company=4,
            promotion_last_5years=0,
        )
        prob = model.predict_proba(df_in)[0][1]
        print(f"\nBurnout cluster prob: {prob:.4f}")
        assert prob > 0.50, (
            f"Выгоревший перфекционист получил низкий риск: {prob:.2%}"
        )

    def test_high_salary_reduces_risk(self, model_artifacts, feature_ranges):
        """При прочих равных высокая зарплата снижает риск."""
        model, le, fc = model_artifacts
        common = dict(
            satisfaction_level=0.5,
            last_evaluation=0.65,
            average_montly_hours=200,
            promotion_last_5years=0,
            time_spend_company=4,
        )
        df_low  = self._make_input(le, fc, feature_ranges,
                      salary=self._encode_salary(le, "low"),  **common)
        df_high = self._make_input(le, fc, feature_ranges,
                      salary=self._encode_salary(le, "high"), **common)

        prob_low  = model.predict_proba(df_low)[0][1]
        prob_high = model.predict_proba(df_high)[0][1]
        print(f"\nRisk: low salary={prob_low:.4f}, high salary={prob_high:.4f}")
        assert prob_high < prob_low, (
            f"Высокая зарплата НЕ снижает риск: low={prob_low:.2%}, high={prob_high:.2%}"
        )

    def test_low_satisfaction_increases_risk(self, model_artifacts, feature_ranges):
        """Снижение удовлетворённости повышает риск."""
        model, le, fc = model_artifacts
        common = dict(
            last_evaluation=0.7,
            average_montly_hours=180,
            promotion_last_5years=0,
            time_spend_company=3,
        )
        df_high_sat = self._make_input(le, fc, feature_ranges,
                          satisfaction_level=0.85, **common)
        df_low_sat  = self._make_input(le, fc, feature_ranges,
                          satisfaction_level=0.15, **common)

        prob_high = model.predict_proba(df_high_sat)[0][1]
        prob_low  = model.predict_proba(df_low_sat)[0][1]
        print(f"\nRisk: high_sat={prob_high:.4f}, low_sat={prob_low:.4f}")
        assert prob_low > prob_high, (
            f"Низкая удовлетворённость НЕ повышает риск: "
            f"high_sat={prob_high:.2%}, low_sat={prob_low:.2%}"
        )

    def test_promotion_reduces_risk(self, model_artifacts, feature_ranges):
        """Повышение в последние 5 лет снижает риск."""
        model, le, fc = model_artifacts
        common = dict(
            satisfaction_level=0.55,
            last_evaluation=0.7,
            average_montly_hours=200,
            time_spend_company=5,
        )
        df_no_promo = self._make_input(le, fc, feature_ranges,
                          promotion_last_5years=0, **common)
        df_promo    = self._make_input(le, fc, feature_ranges,
                          promotion_last_5years=1, **common)

        prob_no  = model.predict_proba(df_no_promo)[0][1]
        prob_yes = model.predict_proba(df_promo)[0][1]
        print(f"\nRisk: no_promo={prob_no:.4f}, promo={prob_yes:.4f}")
        assert prob_yes < prob_no, (
            f"Повышение НЕ снижает риск: no_promo={prob_no:.2%}, promo={prob_yes:.2%}"
        )

    def test_extreme_overwork_high_risk(self, model_artifacts, feature_ranges):
        """Экстремальные переработки при низкой удовлетворённости = высокий риск."""
        model, le, fc = model_artifacts
        df_in = self._make_input(le, fc, feature_ranges,
            satisfaction_level=0.2,
            average_montly_hours=310,
        )
        prob = model.predict_proba(df_in)[0][1]
        print(f"\nExtreme overwork prob: {prob:.4f}")
        assert prob > 0.30, (
            f"Экстремальные переработки не дают высокого риска: {prob:.2%}"
        )




class TestRecommendations:

    def setup_method(self):
        from app import generate_recommendations
        self.gen = generate_recommendations

    def test_low_satisfaction_triggers_factor(self):
        data = {"satisfaction_level": 0.2, "last_evaluation": 0.7,
                "average_montly_hours": 160, "promotion_last_5years": 0,
                "time_spend_company": 1}
        factors, recs, deadline = self.gen(data, 0.8)
        texts = [f["text"] for f in factors]
        assert any("удовлетворенность" in t.lower() for t in texts), (
            f"Низкая удовлетворённость не попала в факторы: {texts}"
        )

    def test_overwork_triggers_factor(self):
        data = {"satisfaction_level": 0.7, "last_evaluation": 0.7,
                "average_montly_hours": 250, "promotion_last_5years": 0,
                "time_spend_company": 1}
        factors, recs, deadline = self.gen(data, 0.6)
        texts = [f["text"] for f in factors]
        assert any("Переработки" in t for t in texts), (
            f"Переработки не попали в факторы: {texts}"
        )

    def test_no_promotion_long_tenure_triggers_factor(self):
        data = {"satisfaction_level": 0.7, "last_evaluation": 0.7,
                "average_montly_hours": 160, "promotion_last_5years": 0,
                "time_spend_company": 5}
        factors, recs, deadline = self.gen(data, 0.4)
        texts = [f["text"] for f in factors]
        assert any("повышения" in t.lower() for t in texts), (
            f"Стагнация не попала в факторы: {texts}"
        )

    def test_good_employee_gets_default_recs(self):
        data = {"satisfaction_level": 0.9, "last_evaluation": 0.85,
                "average_montly_hours": 160, "promotion_last_5years": 1,
                "time_spend_company": 2}
        factors, recs, deadline = self.gen(data, 0.05)
        assert len(recs) > 0, "Нет рекомендаций даже для хорошего сотрудника"
        assert len(factors) == 0, f"Лишние факторы для хорошего сотрудника: {factors}"

    def test_low_evaluation_triggers_factor(self):
        data = {"satisfaction_level": 0.7, "last_evaluation": 0.3,
                "average_montly_hours": 160, "promotion_last_5years": 0,
                "time_spend_company": 1}
        factors, recs, deadline = self.gen(data, 0.5)
        texts = [f["text"] for f in factors]
        assert any("оценка" in t.lower() or "performance" in t.lower() for t in texts), (
            f"Низкая оценка не попала в факторы: {texts}"
        )

    def test_deadline_is_string(self):
        data = {"satisfaction_level": 0.5, "last_evaluation": 0.5,
                "average_montly_hours": 160, "promotion_last_5years": 0,
                "time_spend_company": 1}
        _, _, deadline = self.gen(data, 0.5)
        assert isinstance(deadline, str) and len(deadline) > 0, (
            f"Дедлайн в неверном формате: {deadline!r}"
        )

    def test_tenure_2_years_no_stagnation_factor(self):
        """Стаж < 3 лет без повышения НЕ считается стагнацией."""
        data = {"satisfaction_level": 0.8, "last_evaluation": 0.8,
                "average_montly_hours": 160, "promotion_last_5years": 0,
                "time_spend_company": 2}
        factors, _, _ = self.gen(data, 0.1)
        texts = [f["text"] for f in factors]
        assert not any("лет" in t.lower() for t in texts), (
            f"Стаж 2 года ошибочно считается стагнацией: {texts}"
        )



class TestFlaskAPI:

    VALID_PAYLOAD = {
        "Department":          "sales",
        "salary":              "medium",
        "satisfaction_level":  "0.65",
        "last_evaluation":     "0.72",
        "number_project":      "4",
        "average_montly_hours": "185",
        "time_spend_company":  "3",
        "Work_accident":       "no",
        "promotion_last_5years": "no",
        "employee_id":         "EMP-001",
        "position":            "Менеджер",
    }

    def test_index_returns_200(self, flask_client):
        resp = flask_client.get("/")
        assert resp.status_code == 200

    def test_predict_valid_returns_200(self, flask_client):
        resp = flask_client.post("/predict", data=self.VALID_PAYLOAD)
        assert resp.status_code == 200, (
            f"Валидный запрос вернул {resp.status_code}: {resp.data[:200]}"
        )

    def test_predict_missing_field_returns_400(self, flask_client):
        payload = {k: v for k, v in self.VALID_PAYLOAD.items()
                   if k != "satisfaction_level"}
        resp = flask_client.post("/predict", data=payload)
        assert resp.status_code == 400

    def test_predict_invalid_department_returns_400(self, flask_client):
        payload = dict(self.VALID_PAYLOAD)
        payload["Department"] = "UNKNOWN_DEPT"
        resp = flask_client.post("/predict", data=payload)
        assert resp.status_code == 400

    def test_predict_invalid_salary_returns_400(self, flask_client):
        payload = dict(self.VALID_PAYLOAD)
        payload["salary"] = "very_high"
        resp = flask_client.post("/predict", data=payload)
        assert resp.status_code == 400

    def test_predict_empty_field_returns_400(self, flask_client):
        payload = dict(self.VALID_PAYLOAD)
        payload["last_evaluation"] = ""
        resp = flask_client.post("/predict", data=payload)
        assert resp.status_code == 400

    @pytest.mark.parametrize("dept", [
        "sales", "IT", "hr", "accounting", "management",
        "marketing", "product_mng", "support", "technical", "RandD"
    ])
    def test_predict_all_departments(self, flask_client, dept):
        payload = dict(self.VALID_PAYLOAD)
        payload["Department"] = dept
        resp = flask_client.post("/predict", data=payload)
        assert resp.status_code == 200, (
            f"Отдел '{dept}' вернул {resp.status_code}"
        )

    @pytest.mark.parametrize("salary", ["low", "medium", "high"])
    def test_predict_all_salary_levels(self, flask_client, salary):
        payload = dict(self.VALID_PAYLOAD)
        payload["salary"] = salary
        resp = flask_client.post("/predict", data=payload)
        assert resp.status_code == 200, (
            f"Уровень зарплаты '{salary}' вернул {resp.status_code}"
        )
