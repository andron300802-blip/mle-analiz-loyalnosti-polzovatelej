from src.processing import DataProcessor
from src.export_data import export_orders


def main():
    orders_path = "data/yandex_afisha_data.csv"         # Указать путь к базе заказов
    rates_path = "data/final_tickets_tenge_df.csv"      # Указать путь данным курса валют
    
    # Сохранение файла по пути orders_path
    export_orders(orders_path)
    
    processor = DataProcessor(orders_path, rates_path)

    # Загружаем заказы и курсы валют
    df = processor.load_data_yandex()
    df_kzt_to_rub = processor.load_data_rates()

    # Подготавливаем заказы и формируем профили пользователей
    data_processing = processor.preprocessing(df, df_kzt_to_rub)
    profiles = processor.user_profile(data_processing)

    # Запускаем анализ сегментов, гипотез и корреляций
    processor.profile_analysis(profiles)


if __name__ == "__main__":
    main()