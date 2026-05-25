from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
from calendar import monthrange

app = Flask(__name__)

# Глобальные переменные
model          = None
label_encoders = None
preprocessors  = None
feature_cols   = None
feature_ranges = None   

# Порог риска: >= 50% — высокий, < 50% — низкий
RISK_THRESHOLD = 50.0


def load_model():
    global model, label_encoders, feature_cols, preprocessors, feature_ranges
    try:
        model          = joblib.load('models/xgb_model.pkl')
        label_encoders = joblib.load('models/label_encoders.pkl')
        feature_cols   = joblib.load('models/feature_cols.pkl')
        ranges_path = 'models/feature_ranges.pkl'
        feature_ranges = joblib.load(ranges_path) if os.path.exists(ranges_path) else None
    except Exception as e:
        print(f"Ошибка загрузки: {e}")
        raise


def get_risk_level(prediction_percent: float) -> tuple:

    if prediction_percent >= RISK_THRESHOLD:
        return 'Высокий риск', 'red'
    else:
        return 'Низкий риск', 'green'


def generate_recommendations(data, prediction_prob):
    recommendations = []
    factors = []

    satisfaction = data.get('satisfaction_level', 0.5)
    if satisfaction < 0.4:
        factors.append({
            'sign':  '▼',
            'value': f'{satisfaction * 10:.1f}/10',
            'text':  'Низкая удовлетворенность',
            'color': 'red'
        })
        recommendations.append('Провести 1:1 с руководителем')

    evaluation = data.get('last_evaluation', 0.5)
    if evaluation < 0.5:
        factors.append({
            'sign':  '▼',
            'value': f'{evaluation * 5:.1f}/5',
            'text':  'Низкая оценка по Performance Review',
            'color': 'red'
        })
        recommendations.append('Разработать ИПР')

    hours = data.get('average_montly_hours', 160)
    if hours > 200:
        factors.append({
            'sign':  '▲',
            'value': f'{hours} ч/мес',
            'text':  'Переработки (норма ≤ 200 ч)',
            'color': 'red'
        })
        recommendations.append('Перераспределить задачи внутри команды')

    promotion = data.get('promotion_last_5years', 0)
    tenure    = data.get('time_spend_company', 0)
    if promotion == 0 and tenure >= 3:
        factors.append({
            'sign':  '⚠',
            'value': f'{tenure} лет',
            'text':  'Без повышения за весь стаж',
            'color': 'orange'
        })
        recommendations.append('Предложить план развития')

    if not recommendations:
        recommendations.append('Провести плановую встречу для обсуждения карьерных целей')
        recommendations.append('Предложить участие в интересных проектах')

    # Дедлайн — 1 месяц с момента скоринга
    now        = datetime.now()
    next_month = now.month % 12 + 1
    next_year  = now.year + (1 if now.month == 12 else 0)
    deadline   = now.replace(
        year=next_year,
        month=next_month,
        day=min(now.day, monthrange(next_year, next_month)[1])
    )

    return factors, recommendations, deadline.strftime('%d %B %Y')


@app.route('/')
def index():
    departments = list(label_encoders['Department'].classes_) if label_encoders else []
    salary_map  = label_encoders['salary'] if label_encoders else {}
    salaries    = (
        list(salary_map.keys())
        if isinstance(salary_map, dict)
        else list(salary_map.classes_)
    )
    return render_template('index.html', departments=departments, salaries=salaries)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        form_data = request.form.to_dict()

        # Валидация обязательных полей
        required_fields = [
            'Department', 'salary', 'satisfaction_level',
            'last_evaluation', 'number_project',
            'average_montly_hours', 'time_spend_company'
        ]
        for field in required_fields:
            if not form_data.get(field) or form_data[field] == 'None':
                return jsonify({'error': f'Поле {field} не заполнено'}), 400

        # Валидация категориальных значений
        if form_data['Department'] not in label_encoders['Department'].classes_:
            return jsonify({
                'error': (
                    f'Неверное значение отдела: {form_data["Department"]}. '
                    f'Доступные: {list(label_encoders["Department"].classes_)}'
                )
            }), 400

        salary_map     = label_encoders['salary']
        valid_salaries = (
            list(salary_map.keys())
            if isinstance(salary_map, dict)
            else list(salary_map.classes_)
        )
        if form_data['salary'] not in valid_salaries:
            return jsonify({
                'error': (
                    f'Неверное значение зарплаты: {form_data["salary"]}. '
                    f'Доступные: {valid_salaries}'
                )
            }), 400

        # Сборка признаков
        data = {
            'employee_id':           form_data.get('employee_id', 'N/A'),
            'Department':            form_data['Department'],
            'salary':                form_data['salary'],
            'satisfaction_level':    float(form_data['satisfaction_level']),
            'last_evaluation':       float(form_data['last_evaluation']),
            'number_project':        int(form_data['number_project']),
            'average_montly_hours':  int(form_data['average_montly_hours']),
            'time_spend_company':    int(form_data['time_spend_company']),
            'Work_accident':         1 if form_data.get('Work_accident') == 'yes' else 0,
            'promotion_last_5years': 1 if form_data.get('promotion_last_5years') == 'yes' else 0,
        }

        # Кодирование категориальных признаков
        data['Department'] = int(
            label_encoders['Department'].transform([data['Department']])[0]
        )
        salary_map = label_encoders['salary']
        if isinstance(salary_map, dict):
            data['salary'] = salary_map[data['salary']]
        else:
            data['salary'] = int(salary_map.transform([data['salary']])[0])

        # Подготовка DataFrame 
        df_input = pd.DataFrame([data])
        for col in feature_cols:
            if col not in df_input.columns:
                df_input[col] = 0
        df_input = df_input[feature_cols]

        if feature_ranges:
            for col in feature_cols:
                if col in feature_ranges:
                    df_input[col] = df_input[col].clip(
                        feature_ranges[col]['min'],
                        feature_ranges[col]['max']
                    )

        prediction_prob    = model.predict_proba(df_input)[0][1]
        prediction_percent = round(prediction_prob * 100, 1)

        risk_level, risk_color = get_risk_level(prediction_percent)

        factors, recommendations, deadline = generate_recommendations(
            data, prediction_prob
        )

        result = {
            'employee_id':          form_data.get('employee_id', 'N/A'),
            'department':           form_data['Department'],
            'position':             form_data.get('position', 'Сотрудник'),
            'prediction_prob':      prediction_percent,
            'risk_level':           risk_level,
            'risk_color':           risk_color,
            'factors':              factors,
            'recommendations':      recommendations,
            'deadline':             deadline,
            'satisfaction_display': f"{data['satisfaction_level']:.2f}",
            'review_display':       f"{data['last_evaluation']:.2f}",
            'projects_display':     data['number_project'],
            'hours_display':        data['average_montly_hours'],
            'tenure_display':       data['time_spend_company'],
            'accident_display':     'Да' if data['Work_accident'] == 1 else 'Нет',
            'promotion_display':    'Да' if data['promotion_last_5years'] == 1 else 'Нет',
        }

        return render_template('prediction_card.html', result=result)

    except Exception as e:
        import traceback
        print(f"Ошибка: {e}")
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    if os.path.exists('models/xgb_model.pkl'):
        load_model()
    else:
        print("Модель не найдена. Запустите train_model.py для обучения.")

    app.run(debug=True, host='0.0.0.0', port=5000)
