from src.processing import DataProcessor


def main():
    processor = DataProcessor(
        "data/yandex_afisha_data.csv",
        "data/final_tickets_tenge_df.csv",
    )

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