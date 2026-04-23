import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
import os
from xgboost import XGBRegressor

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Страховые выплаты", layout="wide")

# ==================== ЗАГРУЗКА ДАННЫХ ====================
@st.cache_data
def load_data():
    """Загрузка данных с автоматическим созданием демо-данных"""
    try:
        df = pd.read_csv("data/workers_comp.csv")
        st.success("✅ Данные загружены из файла!")
        return df
    except FileNotFoundError:
        st.warning("Файл не найден. Создаю демо-данные...")
        np.random.seed(42)
        n = 1000
        df = pd.DataFrame({
            'Age': np.random.randint(18, 70, n),
            'WeeklyPay': np.random.randint(300, 2000, n),
            'InitialCaseEstimate': np.random.randint(1000, 50000, n),
            'UltimateIncurredClaimCost': np.random.randint(2000, 80000, n),
            'Gender': np.random.choice(['M', 'F'], n),
            'MaritalStatus': np.random.choice(['Single', 'Married', 'Divorced'], n)
        })
        os.makedirs('data', exist_ok=True)
        df.to_csv('data/workers_comp.csv', index=False)
        st.success("✅ Демо-данные созданы и сохранены!")
        return df

# ==================== ПРОДВИНУТЫЙ FEATURE ENGINEERING ====================
def create_features(df):
    """Создание дополнительных признаков"""
    df = df.copy()
    
    # Признаки взаимодействия
    if 'Age' in df.columns and 'WeeklyPay' in df.columns:
        df['Age_x_WeeklyPay'] = df['Age'] * df['WeeklyPay']
    
    if 'Age' in df.columns and 'InitialCaseEstimate' in df.columns:
        df['Age_x_InitialEstimate'] = df['Age'] * df['InitialCaseEstimate']
    
    # Отношения
    if 'InitialCaseEstimate' in df.columns and 'WeeklyPay' in df.columns:
        df['Estimate_to_Pay_Ratio'] = df['InitialCaseEstimate'] / (df['WeeklyPay'] + 1)
    
    # Логарифмическое преобразование
    for col in ['UltimateIncurredClaimCost', 'InitialCaseEstimate']:
        if col in df.columns:
            df[f'log_{col}'] = np.log1p(df[col])
    
    return df

# ==================== ГЛАВНАЯ СТРАНИЦА ====================
def main_page():
    st.title("🏥 Прогнозирование стоимости страховых выплат")
    st.markdown("---")
    
    # Загрузка данных
    df = load_data()
    st.success(f"✅ Данные загружены: {df.shape[0]} записей, {df.shape[1]} признаков")
    
    # Предобработка
    df = create_features(df)
    
    # Отображение данных
    with st.expander("📊 Просмотр данных"):
        st.dataframe(df.head(100))
    
    # Выбор целевой переменной
    target_options = [col for col in df.columns if 'Ultimate' in col or 'Claim' in col or 'Cost' in col]
    if not target_options:
        target_options = df.select_dtypes(include=[np.number]).columns.tolist()
    
    target_col = st.selectbox("🎯 Выбери целевую переменную", target_options)
    
    # Выбор признаков
    feature_cols = st.multiselect("🔧 Выбери признаки для обучения",
                                   [col for col in df.columns if col != target_col],
                                   default=[col for col in df.columns if col != target_col][:5])
    
    if st.button("🚀 Обучить модель"):
        with st.spinner("Обучение модели..."):
            # Подготовка данных
            X = df[feature_cols].copy()
            y = df[target_col]
            
            # Обработка категориальных
            for col in X.select_dtypes(include=['object']).columns:
                X[col] = LabelEncoder().fit_transform(X[col])
            
            # Заполнение пропусков
            X = X.fillna(0)
            
            # Масштабирование
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            # Разделение
            X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
            
            # Обучение XGBoost
            model = XGBRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            
            # Оценка
            y_pred = model.predict(X_test)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            
            st.session_state['model'] = model
            st.session_state['scaler'] = scaler
            
            # Результаты
            st.success("✅ Обучение завершено!")
            
            col1, col2, col3 = st.columns(3)
            col1.metric("MAE", f"${mae:,.0f}")
            col2.metric("RMSE", f"${rmse:,.0f}")
            col3.metric("R² Score", f"{r2:.3f}")
            
            # График
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.scatter(y_test, y_pred, alpha=0.5)
            ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
            ax.set_xlabel("Фактические значения")
            ax.set_ylabel("Предсказанные значения")
            ax.set_title("Предсказания vs Факт")
            st.pyplot(fig)
    
    # Предсказание
    st.markdown("---")
    st.header("🔮 Предсказание для нового случая")
    
    if 'model' in st.session_state:
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Возраст", 18, 80, 35)
            weekly_pay = st.number_input("Еженедельная зарплата ($)", 100, 5000, 800)
        with col2:
            initial_estimate = st.number_input("Начальная оценка ($)", 1000, 100000, 15000)
            gender = st.selectbox("Пол", ["M", "F"])
        
        if st.button("💵 Предсказать стоимость"):
            input_data = pd.DataFrame([[age, weekly_pay, initial_estimate, gender]], 
                                      columns=['Age', 'WeeklyPay', 'InitialCaseEstimate', 'Gender'])
            le = LabelEncoder()
            input_data['Gender'] = le.fit_transform(input_data['Gender'])
            input_scaled = st.session_state['scaler'].transform(input_data)
            prediction = st.session_state['model'].predict(input_scaled)[0]
            st.success(f"💰 Прогнозируемая стоимость возмещения: **${prediction:,.2f}**")

# ==================== ЗАПУСК ====================
if __name__ == "__main__":
    main_page()