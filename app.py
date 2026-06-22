# ============================================================
# Flask Web Application — Student Dropout Risk Prediction
# Dataset: UCI #697 — Predict Students' Dropout and Academic Success
# ============================================================

from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load saved model package (model + scaler + feature names)
model_data = joblib.load('model.pkl')
model      = model_data['model']
scaler     = model_data['scaler']
features   = model_data['features']
model_name = model_data.get('model_name', 'Best Model')


# ── Home page ─────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


# ── Predict route ─────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # ── Read user inputs (new user-friendly scales) ───────
        adm_pct  = float(request.form['admission_grade'])   # 0–100 %
        sem1_gpa = float(request.form['sem1_grade'])         # 0–4 GPA
        sem2_gpa = float(request.form['sem2_grade'])         # 0–4 GPA
        sem1_app = int(request.form['sem1_approved'])        # 0–10
        sem2_app = int(request.form['sem2_approved'])        # 0–10
        age      = int(request.form['age'])
        scholar  = int(request.form.get('scholarship', 0))
        tuition  = int(request.form.get('tuition_up_to_date', 0))
        debtor   = int(request.form.get('debtor', 0))
        gender   = int(request.form['gender'])

        # ── Scale conversion to match UCI training data ───────
        #   Admission grade : user  0–100%  →  UCI 0–200  (× 2)
        #   Semester grade  : user  0–4 GPA →  UCI 0–20   (× 5)
        #   Courses approved: user  0–10    →  UCI 0–10   (unchanged)
        input_data = {
            'age'               : age,
            'admission_grade'   : adm_pct  * 2,
            'sem1_grade'        : sem1_gpa * 5,
            'sem1_approved'     : sem1_app,
            'sem2_grade'        : sem2_gpa * 5,
            'sem2_approved'     : sem2_app,
            'scholarship'       : scholar,
            'tuition_up_to_date': tuition,
            'debtor'            : debtor,
            'gender'            : gender,
        }

        input_df     = pd.DataFrame([input_data])[features]
        input_scaled = scaler.transform(input_df)

        prediction  = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]

        # ── Risk level ────────────────────────────────────────
        if probability < 0.35:
            risk_level, risk_color, risk_icon = 'Low',    '#16a34a', '✅'
        elif probability < 0.65:
            risk_level, risk_color, risk_icon = 'Medium', '#d97706', '⚠️'
        else:
            risk_level, risk_color, risk_icon = 'High',   '#dc2626', '🚨'

        result = {
            'prediction'        : 'At Risk'     if prediction == 1 else 'Not At Risk',
            'is_at_risk'        : bool(prediction == 1),
            'probability'       : round(probability * 100, 1),
            'risk_level'        : risk_level,
            'risk_color'        : risk_color,
            'risk_icon'         : risk_icon,
            'model_name'        : model_name,
            # Pass original user-scale values for display
            'age'               : age,
            'admission_grade'   : adm_pct,
            'sem1_grade'        : sem1_gpa,
            'sem2_grade'        : sem2_gpa,
            'sem1_approved'     : sem1_app,
            'sem2_approved'     : sem2_app,
            'scholarship'       : bool(scholar),
            'tuition_up_to_date': bool(tuition),
            'debtor'            : bool(debtor),
            'gender'            : 'Male' if gender == 1 else 'Female',
        }

        return render_template('result.html', result=result)

    except Exception as exc:
        return (f'<h2 style="font-family:sans-serif;color:crimson">Error: {exc}</h2>'
                f'<a href="/">← Go Back</a>'), 400


# ── Analytics page ────────────────────────────────────────────
@app.route('/analytics')
def analytics():
    chart_files = [
        'grade_distribution', 'absence_rate', 'at_risk_comparison',
        'model_comparison', 'confusion_matrices', 'feature_importance',
    ]
    charts  = {n: os.path.exists(f'static/charts/{n}.png') for n in chart_files}
    metrics = model_data.get('metrics', {})
    return render_template('analytics.html', charts=charts,
                           model_name=model_name, metrics=metrics)


# ── Run ───────────────────────────────────────────────────────
if __name__ == '__main__':
    print('=' * 50)
    print('  Student Dropout Risk Analysis — Flask App')
    print(f'  Model : {model_name}')
    print('  URL   : http://127.0.0.1:5000')
    print('=' * 50)
    app.run(debug=True, host='0.0.0.0', port=5000)
