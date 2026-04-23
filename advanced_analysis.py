import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

def advanced_analysis_page():
    st.title("📊 Углубленный анализ датасета")
    
    # Загрузка данных
    df = pd.read_csv("data/workers_comp.csv")
    
    # 1. Временной анализ
    st.header("📈 Временной анализ")
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df['YearMonth'] = df['Date'].dt.to_period('M')
        
        monthly_sales = df.groupby('YearMonth')['UltimateIncurredClaimCost'].sum().reset_index()
        monthly_sales['YearMonth'] = monthly_sales['YearMonth'].astype(str)
        
        fig = px.line(monthly_sales, x='YearMonth', y='UltimateIncurredClaimCost',
                      title='Динамика страховых выплат по месяцам')
        st.plotly_chart(fig, use_container_width=True)
    
    # 2. Распределение целевой переменной
    st.header("📊 Распределение целевой переменной")
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots()
        sns.histplot(df['UltimateIncurredClaimCost'], kde=True, ax=ax)
        ax.set_title("Гистограмма выплат")
        ax.set_xlabel("Стоимость возмещения")
        st.pyplot(fig)
    
    with col2:
        fig, ax = plt.subplots()
        sns.boxplot(y=df['UltimateIncurredClaimCost'], ax=ax)
        ax.set_title("Boxplot выплат (выбросы)")
        st.pyplot(fig)
    
    # 3. Корреляционный анализ
    st.header("🔥 Корреляционная матрица")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr_matrix = df[numeric_cols].corr()
    
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
    ax.set_title("Корреляция между признаками")
    st.pyplot(fig)
    
    # 4. Анализ категориальных переменных
    st.header("🏷️ Анализ категориальных признаков")
    
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols[:3]:  # Первые 3 категориальных
        fig, ax = plt.subplots(figsize=(10, 5))
        df.boxplot(column='UltimateIncurredClaimCost', by=col, ax=ax)
        ax.set_title(f"Выплаты по категориям: {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Стоимость возмещения")
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    # 5. Сравнение начальной оценки и итоговой стоимости
    st.header("🎯 Начальная оценка vs Итоговая стоимость")
    
    if 'InitialCaseEstimate' in df.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(df['InitialCaseEstimate'], df['UltimateIncurredClaimCost'], alpha=0.5)
        ax.plot([df['InitialCaseEstimate'].min(), df['InitialCaseEstimate'].max()],
                [df['InitialCaseEstimate'].min(), df['InitialCaseEstimate'].max()],
                'r--', lw=2, label='Идеальное совпадение')
        ax.set_xlabel("Начальная оценка")
        ax.set_ylabel("Итоговая стоимость")
        ax.set_title("Сравнение начальной оценки и итоговой стоимости")
        ax.legend()
        st.pyplot(fig)
        
        # Ошибка начальной оценки
        df['EstimateError'] = abs(df['UltimateIncurredClaimCost'] - df['InitialCaseEstimate']) / df['UltimateIncurredClaimCost']
        st.metric("Средняя относительная ошибка начальной оценки", f"{df['EstimateError'].mean():.1%}")

def show():
    advanced_analysis_page()

if __name__ == "__main__":
    show()