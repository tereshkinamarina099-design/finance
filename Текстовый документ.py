import pandas as pd
import numpy as np
from typing import List, Dict, Union
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

def load_sales_data(file_path: str) -> pd.DataFrame:
    """
    Загружает данные из CSV, выбирая только необходимые столбцы.
    
    Параметры:
        file_path (str): путь к CSV файлу
    
    Возвращает:
        pd.DataFrame: DataFrame с колонками 'Date', 'Product line', 'Quantity', 'Unit price', 'Total'
    """
    # Загружаем полный датасет
    df = pd.read_csv(file_path)
    # Выбираем только нужные столбцы
    selected_columns = ['Date', 'Product line', 'Quantity', 'Unit price', 'Total']
    df = df[selected_columns]
    # Преобразуем дату в тип datetime для удобства
    df['Date'] = pd.to_datetime(df['Date'])
    return df


def calculate_total_sales(df: pd.DataFrame) -> np.float64:
    """
    Рассчитывает общую сумму продаж.
    
    Параметры:
        df (pd.DataFrame): DataFrame с колонкой 'Total'
    
    Возвращает:
        np.float64: общая сумма продаж
    """
    return np.float64(df['Total'].sum())


def get_top_products(df: pd.DataFrame, n: int) -> List[str]:
    """
    Определяет n продуктовых линий с наибольшим общим количеством проданных единиц.
    
    Параметры:
        df (pd.DataFrame): DataFrame с колонками 'Product line' и 'Quantity'
        n (int): количество топ-продуктов
    
    Возвращает:
        List[str]: список названий продуктовых линий
    """
    # Группируем по продуктовой линии и суммируем количество
    product_qty = df.groupby('Product line')['Quantity'].sum()
    # Сортируем по убыванию и берем первые n
    top_n = product_qty.nlargest(n).index.tolist()
    return top_n


def create_daily_sales_array(df: pd.DataFrame) -> np.ndarray:
    """
    Создает одномерный массив NumPy с суммами продаж за каждый день.
    
    Параметры:
        df (pd.DataFrame): DataFrame с колонками 'Date' и 'Total'
    
    Возвращает:
        np.ndarray: массив сумм продаж по дням
    """
    # Группируем по дате и суммируем Total
    daily_sales = df.groupby('Date')['Total'].sum()
    # Возвращаем как массив NumPy
    return daily_sales.values


def normalize_prices(df: pd.DataFrame) -> np.ndarray:
    """
    Нормализует цены (столбец 'Unit price') с помощью StandardScaler.
    
    Параметры:
        df (pd.DataFrame): DataFrame с колонкой 'Unit price'
    
    Возвращает:
        np.ndarray: нормализованные цены
    """
    scaler = StandardScaler()
    prices = df[['Unit price']].values  # ожидаем 2D массив для scaler
    normalized = scaler.fit_transform(prices)
    # Возвращаем одномерный массив
    return normalized.flatten()


def calculate_sales_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Рассчитывает корреляцию между количеством и ценой для каждой продуктовой линии.
    
    Параметры:
        df (pd.DataFrame): DataFrame с колонками 'Product line', 'Quantity', 'Unit price'
    
    Возвращает:
        pd.DataFrame: DataFrame с колонками 'Product line' и 'Correlation'
    """
    correlations = []
    # Для каждой уникальной продуктовой линии
    for product in df['Product line'].unique():
        subset = df[df['Product line'] == product]
        # Вычисляем корреляцию Пирсона между Quantity и Unit price
        corr = subset['Quantity'].corr(subset['Unit price'])
        correlations.append({'Product line': product, 'Correlation': corr})
    return pd.DataFrame(correlations)


def predict_next_month_sales(df: pd.DataFrame) -> Dict[str, float]:
    """
    Прогнозирует продажи на следующий месяц для каждой продуктовой линии
    с помощью линейной регрессии.
    
    Параметры:
        df (pd.DataFrame): DataFrame с колонками 'Date', 'Product line', 'Total'
    
    Возвращает:
        Dict[str, float]: словарь {продуктовая_линия: прогноз_продаж}
    """
    # Преобразуем даты в числовой формат (дни от минимальной даты)
    df = df.copy()
    min_date = df['Date'].min()
    df['Days'] = (df['Date'] - min_date).dt.days
    
    # Определяем последнюю дату в данных и дату "следующий месяц"
    last_date = df['Date'].max()
    next_month_date = last_date + pd.Timedelta(days=30)
    next_month_days = (next_month_date - min_date).days
    
    predictions = {}
    # Для каждой продуктовой линии строим свою модель
    for product in df['Product line'].unique():
        product_df = df[df['Product line'] == product]
        # Агрегируем продажи по дням (сумма Total за день)
        daily = product_df.groupby('Days')['Total'].sum().reset_index()
        if len(daily) < 2:
            # Если данных недостаточно, прогноз = последнее значение
            pred = daily['Total'].iloc[-1] if not daily.empty else 0.0
        else:
            X = daily[['Days']].values
            y = daily['Total'].values
            model = LinearRegression()
            model.fit(X, y)
            pred = model.predict([[next_month_days]])[0]
        predictions[product] = float(pred)
    return predictions


def create_sales_report(df: pd.DataFrame) -> Dict[str, Union[float, List[str], Dict[str, float]]]:
    """
    Создает итоговый отчет о продажах.
    
    Параметры:
        df (pd.DataFrame): DataFrame с данными о продажах
    
    Возвращает:
        Dict: словарь с полями 'total_sales', 'top_3_product_lines', 'next_month_forecast'
    """
    total_sales = calculate_total_sales(df)
    top_3 = get_top_products(df, 3)
    forecast = predict_next_month_sales(df)
    
    report = {
        'total_sales': float(total_sales),
        'top_3_product_lines': top_3,
        'next_month_forecast': forecast
    }
    return report


# Пример использования (если запустить скрипт самостоятельно)
if __name__ == "__main__":
    # Загружаем данные
    df = load_sales_data('supermarket_sales.csv')
    print("Данные загружены. Первые 5 строк:")
    print(df.head())
    
    # Тестируем функции
    total = calculate_total_sales(df)
    print(f"\nОбщая сумма продаж: {total}")
    
    top3 = get_top_products(df, 3)
    print(f"Топ-3 продуктовых линии: {top3}")
    
    daily_array = create_daily_sales_array(df)
    print(f"Массив ежедневных продаж (первые 5): {daily_array[:5]}")
    
    normalized = normalize_prices(df)
    print(f"Нормализованные цены (первые 5): {normalized[:5]}")
    
    corr_df = calculate_sales_correlation(df)
    print("\nКорреляция Quantity vs Unit price по продуктам:")
    print(corr_df)
    
    forecast = predict_next_month_sales(df)
    print("\nПрогноз продаж на следующий месяц:")
    for prod, pred in forecast.items():
        print(f"  {prod}: {pred:.2f}")
    
    report = create_sales_report(df)
    print("\nИтоговый отчет:")
    print(report)