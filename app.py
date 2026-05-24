from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime, timedelta

app = Flask(__name__)

# Глобальные переменные
model = None
label_encoders = None
preprocessors = None 
feature_cols = None

def load_model():
    global model, label_encoders, feature_cols, preprocessors
    try:
        model = joblib.load('models/xgb_model.pkl')
        label_encoders = joblib.load('models/label_encoders.pkl')
        feature_cols = joblib.load('models/feature_cols.pkl')
    except Exception as e:
        print(f"Ошибка загрузки: {e}")
        raise

def generate_recommendations(data, prediction_prob):
    recommendations = []
    factors = []
    
    # Удовлетворенность
    satisfaction = data.get('satisfaction_level', 0.5)
    if satisfaction < 0.4:
        factors.append({
            'text': f'Низкая удовлетворенность ({satisfaction:.2f})',
            'color': 'red'
        })
        recommendations.append('Провести 1:1 с руководителем для выявления причин недовольства')
    
    # Оценка ревью
    evaluation = data.get('last_evaluation', 0.5)
    if evaluation < 0.5:
        factors.append({
            'text': f'Низкая оценка по Performance Review ({evaluation:.2f})',
            'color': 'red'
        })
        recommendations.append('Разработать план повышения эффективности')
    
    # Переработки
    hours = data.get('average_montly_hours', 160)
    if hours > 200:
        factors.append({
            'text': f'Переработки ({hours:.0f} ч/мес)',
            'color': 'red'
        })
        recommendations.append('Сократить переработки (перераспределить задачи)')
    
    # Карьерная стагнация
    promotion = data.get('promotion_last_5years', 0)
    tenure = data.get('time_spend_company', 0)
    if promotion == 0 and tenure >= 3:
        factors.append({
            'text': f'Стаж ≥ {tenure:.0f} лет без повышения',
            'color': 'orange'
        })
        recommendations.append('Предложить план развития / бонус')
    
    if not recommendations:
        recommendations.append('Провести плановую встречу для обсуждения карьерных целей')
        recommendations.append('Предложить участие в интересных проектах')
    
    deadline = datetime.now() + timedelta(days=14)
    
    return factors, recommendations, deadline.strftime('%d %B').replace(' 0', ' ')

@app.route('/')
def index():
    departments = list(label_encoders['Department'].classes_) if label_encoders else []
    salaries = list(label_encoders['salary'].classes_) if label_encoders else []
    return render_template('index.html', departments=departments, salaries=salaries)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Получение данных из формы
        form_data = request.form.to_dict()
        
        # Проверка наличия всех обязательных полей
        required_fields = ['Department', 'salary', 'satisfaction_level', 
                          'last_evaluation', 'number_project', 
                          'average_montly_hours', 'time_spend_company']
        
        for field in required_fields:
            if field not in form_data or not form_data[field] or form_data[field] == 'None':
                return jsonify({'error': f'Поле {field} не заполнено'}), 400
        
        # Проверка, что значения Department и salary существуют в энкодерах
        if form_data['Department'] not in label_encoders['Department'].classes_:
            return jsonify({
                'error': f'Неверное значение отдела: {form_data["Department"]}. '
                        f'Доступные: {list(label_encoders["Department"].classes_)}'
            }), 400
        
        if form_data['salary'] not in label_encoders['salary'].classes_:
            return jsonify({
                'error': f'Неверное значение зарплаты: {form_data["salary"]}. '
                        f'Доступные: {list(label_encoders["salary"].classes_)}'
            }), 400
        
        data = {
            'employee_id': form_data.get('employee_id', 'N/A'),
            'Department': form_data['Department'],
            'salary': form_data['salary'],
            'satisfaction_level': float(form_data['satisfaction_level']),
            'last_evaluation': float(form_data['last_evaluation']),
            'number_project': int(form_data['number_project']),
            'average_montly_hours': int(form_data['average_montly_hours']),
            'time_spend_company': int(form_data['time_spend_company']),
            'Work_accident': 1 if form_data.get('Work_accident') == 'yes' else 0,
            'promotion_last_5years': 1 if form_data.get('promotion_last_5years') == 'yes' else 0
        }
        
        # Кодирование категориальных признаков
        data['Department'] = int(label_encoders['Department'].transform([data['Department']])[0])
        data['salary'] = int(label_encoders['salary'].transform([data['salary']])[0])
        
        # Подготовка DataFrame
        df_input = pd.DataFrame([data])
        
        # Добавляем отсутствующие колонки
        for col in feature_cols:
            if col not in df_input.columns:
                df_input[col] = 0
        
        # Приводим к правильному порядку
        df_input = df_input[feature_cols]
        
        # Прогнозирование
        prediction = model.predict(df_input)[0]
        prediction_prob = model.predict_proba(df_input)[0][1]
        prediction_percent = round(prediction_prob * 100, 1)
        
        # Определение уровня риска
        if prediction_percent >= 70:
            risk_level = 'Высокий риск'
            risk_color = 'red'
        elif prediction_percent >= 40:
            risk_level = 'Средний риск'
            risk_color = 'orange'
        else:
            risk_level = 'Низкий риск'
            risk_color = 'green'
        
        # Генерация рекомендаций
        factors, recommendations, deadline = generate_recommendations(data, prediction_prob)
        
        result = {
            'employee_id': data['employee_id'],
            'department': form_data['Department'],
            'position': form_data.get('position', 'Сотрудник'),
            'prediction_prob': prediction_percent,
            'risk_level': risk_level,
            'risk_color': risk_color,
            'factors': factors,
            'recommendations': recommendations,
            'deadline': deadline,
            'satisfaction_display': round(data['satisfaction_level'], 2),
            'review_display': round(data['last_evaluation'], 2)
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