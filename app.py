import pandas as pd
import numpy as np
from flask import Flask, render_template, request
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.model_selection import KFold
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as imbpipeline
import joblib
import os
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)

def build_model():
    # Load dataset dengan nama kolom yang benar
    df = pd.read_csv('diabetes.csv', names=[
        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
    ], skiprows=1)
    
    # Imputasi dengan mean
    cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df[cols] = df[cols].replace(0, np.nan)
    df.fillna(df.mean(), inplace=True)
    
    # Penanganan outlier dengan median
    for col in df.columns[:-1]:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - (1.5 * iqr)
        upper_bound = q3 + (1.5 * iqr)
        
        median_val = df[col].median()
        df[col] = np.where((df[col] < lower_bound) | (df[col] > upper_bound), 
                          median_val, df[col])
    
    # Pastikan tidak ada nilai negatif
    df = df.clip(lower=0)
    
    # Split data
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    # Pipeline
    pipeline = imbpipeline([
        ('feature_selection', SelectKBest(score_func=chi2, k=6)),
        ('smote', SMOTE(random_state=42)),
        ('classifier', RandomForestClassifier(
            n_estimators=10, 
            random_state=42,
        ))
    ])
    
    # 10-fold cross validation
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    cv_scores = []
    
    for train_index, test_index in kf.split(X):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        
        pipeline.fit(X_train, y_train)
        cv_scores.append(pipeline.score(X_test, y_test))
    
    print(f'Cross-validation Accuracy: {np.mean(cv_scores):.2f}')
    
    # Train final model
    pipeline.fit(X, y)
    return pipeline

# Inisialisasi model
if not os.path.exists('diabetes_model.pkl'):
    print("Building new model...")
    model = build_model()
    joblib.dump(model, 'diabetes_model.pkl')
    preprocessor = model.named_steps['feature_selection']
    joblib.dump(preprocessor, 'preprocessing.pkl')
else:
    print("Loading existing model...")
    model = joblib.load('diabetes_model.pkl')
    preprocessor = joblib.load('preprocessing.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Terima data input
    features = [
        float(request.form['Pregnancies']),
        float(request.form['Glucose']),
        float(request.form['BloodPressure']),
        float(request.form['SkinThickness']),
        float(request.form['Insulin']),
        float(request.form['BMI']),
        float(request.form['DiabetesPedigreeFunction']),
        float(request.form['Age'])
    ]
    
    # Preprocessing
    cols = ['Pregnancies','Glucose','BloodPressure','SkinThickness',
            'Insulin','BMI','DiabetesPedigreeFunction','Age']
    input_data = pd.DataFrame([features], columns=cols)
    
    # Pastikan tidak ada nilai negatif
    input_data = input_data.clip(lower=0)
    
    # Transformasi fitur
    selected_features = preprocessor.transform(input_data)
    
    # Prediksi
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    
    # Format hasil
    result = "Positif Diabetes" if prediction == 1 else "Negatif Diabetes"
    
    # Rekomendasi
    if prediction == 1:
        recommendation = "Hasil pemeriksaan menunjukkan bahwa Anda menderita diabetes. Disarankan untuk segera berkonsultasi dengan tenaga medis untuk diagnosis lebih lanjut dan pengobatan. Mulailah menerapkan gaya hidup sehat dan kontrol kadar gula darah Anda secara teratur."
    else:
        recommendation = "Hasil pemeriksaan menunjukkan bahwa Anda tidak menderita diabetes. Pertahankan gaya hidup sehat dengan berolahraga secara teratur, menjaga pola makan seimbang, dan melakukan pemeriksaan kesehatan rutin."
    
    return render_template('result.html', 
                           result=result, 
                           probability=f'{probability:.2%}',
                           recommendation=recommendation)

if __name__ == '__main__':
    app.run(debug=True)