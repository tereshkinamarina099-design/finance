import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from xgboost import XGBRegressor

def shap_explanation_page():
    st.title("🔍 Интерпретация предсказаний с SHAP")
    
    # Загрузка и обучение модели
    df = pd.read_csv("data/workers_comp.csv")
    
    # Подготовка данных
    target = 'UltimateIncurredClaimCost'
    features = [col for col in df.columns if col != target][:10]
    
    X = df[features].copy()
    y = df[target]
    
    # Обработка категориальных
    for col in X.select_dtypes(include=['object']).columns:
        X[col] = LabelEncoder().fit_transform(X[col])
    
    # Масштабирование
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Разделение и обучение
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    model = XGBRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # SHAP анализ
    st.header("📊 SHAP анализ модели")
    
    # Создаем SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test[:100])  # Для скорости берем 100 примеров
    
    # 1. Summary plot
    st.subheader("1. Важность признаков (Summary Plot)")
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test[:100], feature_names=features, show=False)
    st.pyplot(fig)
    
    # 2. Bar plot
    st.subheader("2. Средняя важность признаков")
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test[:100], feature_names=features, plot_type="bar", show=False)
    st.pyplot(fig)
    
    # 3. Waterfall plot для одного предсказания
    st.subheader("3. Waterfall Plot (для одного предсказания)")
    
    sample_idx = st.slider("Выбери пример для объяснения", 0, min(99, len(X_test)-1), 0)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    shap.waterfall_plot(shap.Explanation(values=shap_values[sample_idx],
                                          base_values=explainer.expected_value,
                                          data=X_test[sample_idx],
                                          feature_names=features),
                        show=False)
    st.pyplot(fig)
    
    # 4. Force plot
    st.subheader("4. Force Plot (влияние признаков)")
    st.pyplot(shap.force_plot(explainer.expected_value, shap_values[sample_idx], 
                               X_test[sample_idx], feature_names=features, matplotlib=True))

def show():
    shap_explanation_page()

if __name__ == "__main__":
    show()