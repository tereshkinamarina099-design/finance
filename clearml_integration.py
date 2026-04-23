from clearml import Task, Logger, Dataset, OutputModel
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt

def clearml_training():
    """
    Обучение модели с отслеживанием в ClearML
    Для запуска требуется настроить clearml.conf
    """
    
    # Инициализация задачи
    task = Task.init(project_name="Workers Compensation", 
                     task_name="XGBoost Training")
    
    # 1. Работа с датасетом через ClearML
    # dataset = Dataset.create(dataset_name="Workers Compensation Data")
    # df = pd.read_csv("data/workers_comp.csv")
    # df.to_csv("workers_comp_data.csv", index=False)
    # dataset.add_files("workers_comp_data.csv")
    # dataset.upload()
    # dataset.finalize()
    
    # Загрузка данных
    df = pd.read_csv("data/workers_comp.csv")
    
    # Параметры модели
    params = {
        "model_type": "XGBoost",
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 7,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    }
    
    # Логируем параметры
    task.connect(params)
    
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
    
    # Разделение
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # Обучение
    model = XGBRegressor(**params, random_state=42)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    # Предсказания
    y_pred = model.predict(X_test)
    
    # Метрики
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    # Логирование метрик
    logger = task.get_logger()
    logger.report_scalar(title="Metrics", series="MAE", value=mae, iteration=0)
    logger.report_scalar(title="Metrics", series="RMSE", value=rmse, iteration=0)
    logger.report_scalar(title="Metrics", series="R2", value=r2, iteration=0)
    
    # Логирование графика
    fig, ax = plt.subplots()
    ax.scatter(y_test, y_pred, alpha=0.5)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Predictions vs Actual")
    logger.report_matplotlib_figure(title="Model Performance", 
                                     series="Scatter Plot", 
                                     figure=fig, iteration=0)
    
    # Сохранение модели
    joblib.dump(model, "model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    
    # Регистрация в ClearML
    output_model = OutputModel(task=task, framework="XGBoost")
    output_model.update_weights(weights_filename="model.pkl")
    
    print(f"✅ Обучение завершено!")
    print(f"MAE: ${mae:,.0f}")
    print(f"RMSE: ${rmse:,.0f}")
    print(f"R²: {r2:.3f}")
    
    task.close()
    
    return model, scaler

if __name__ == "__main__":
    clearml_training()