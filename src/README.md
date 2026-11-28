DataProcessor - класс

load_data_yandex("path\yandex_afisha_data.csv") - чтение файла "yandex_afisha_data.csv"
load_data_rates("path\final_tickets_tenge_df.csv") - чтение файла "final_tickets_tenge_df.csv"

preprocessing(data_yandex, data_rates) - предобработка данных yandex_afisha_data
- data_yandex - данные о заказах;
- data_rates - данные о курсе валюты (тенге к рублю);

user_profile(data_preprocessing) - создание профиля пользователя
- data_preprocessing - обработанный датафрейм в preprocessing()

profile_analysis(profile) - анализ и отчет
- profile - созданный в user_profile() профиль
