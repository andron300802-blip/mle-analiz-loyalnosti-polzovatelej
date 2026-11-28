# Анализ данных
import pandas as pd

# Коэффициент корреляции phi_k
from phik import phik_matrix

class DataProcessor:
    # путь к csv-файлам
    def __init__(self, yandex_data_path, kz_ru_path):
        self.yandex_data_path = yandex_data_path
        self.kz_ru_path = kz_ru_path

    # Чтение - Яндекс Афиша
    def load_data_yandex(self):
        df = pd.read_csv(
            self.yandex_data_path,
            parse_dates=["order_dt", "order_ts"]
        )
        print("Загружен файл 'yandex_afisha_data.csv'")
        print(f"Рармером: {df.shape}", end='\n\n')
        return df

    # Чтение - курс тенге к рублю
    def load_data_rates(self):
        df_kzt_to_rub = pd.read_csv(
            self.kz_ru_path,
            parse_dates=['data']
        )
        print("Загружен файл 'final_tickets_tenge_df.csv'")
        print(f"Рармером: {df_kzt_to_rub.shape}", end='\n\n')
        return df_kzt_to_rub

    # Предобработка
    def preprocessing(self, df, df_kzt_to_rub):
        df_size = df.shape
        # 1
        # Новый столбце `revenue_rub` в `df`. Содержит выручку в рублях
        df_kzt_to_rub['coef'] = df_kzt_to_rub['curs'] / 100
        df_kzt_to_rub = df_kzt_to_rub.set_index('data')['coef']

        df['revenue_rub'] = df['revenue'].astype(float)

        mask_coef = df.loc[df['currency_code'] == 'kzt', 'order_dt'].map(df_kzt_to_rub) 
        df.loc[df['currency_code'] == 'kzt', 'revenue_rub'] = \
            df.loc[df['currency_code'] == 'kzt', 'revenue'] * mask_coef

        df["revenue_rub"] = df["revenue_rub"].round(2)

        # 2
        # Понижение разрядности
        df['days_since_prev'] = df['days_since_prev'].astype('Int64')

        for col in ['order_id', 'tickets_count', 'days_since_prev', 'event_id']:
            df[col] = pd.to_numeric(df[col], downcast='integer')

        # 3
        # Удаление дубликатов
        
        dup_list = [                   
            'user_id',
            'order_ts',
            'device_type_canonical',
            'service_name',
            'event_id',
            'revenue_rub',
        ]

        df = df.sort_values("order_id")\
            .drop_duplicates(subset=dup_list, keep="first")

        # Вывод
        print("В процессе предобработки данных:")
        print("-валюта преобразована в рубли в столбце 'revenue_rub'")
        print("-понижена разрядность числовых столбцов")
        print("-удалены дубликаты")
        print(f"Размер выборки до / после: {df_size} / {df.shape}", end='\n\n')

        return df

    # Профиль пользователей
    def user_profile(self, df):
        df_sort = df.sort_values(['user_id', 'order_ts'])   # Сортировка по order_ts     
        revenue_filter = (df['revenue_rub'] < df['revenue_rub'].quantile(0.99))\
            & (df['revenue_rub'] > 0)                       # Фильтр для выручки revenue_rub

        df_user_profile = df_sort.groupby('user_id').agg(
        first_order_ts=('order_ts', 'min'),                 # Первый заказ
        last_order_ts=('order_ts', 'max'),                  # Последний заказ
        count_order=('order_id', 'count'),                  # Количество заказов
        avg_time_between_order=('days_since_prev', 'mean')  # Среднее количество дней между заказами
        )
        # Средняя выручка с заказа 'avg_revenue_per_orders'
        df_user_profile['avg_revenue_per_orders']= (
            df[revenue_filter].groupby('user_id')['revenue_rub'].mean()
        )           # Средняя стоимость заказа с учетом фильтра                                       

        df_first_order = (
            df_sort
            .drop_duplicates(subset='user_id', keep='first')
            .set_index('user_id')
            [['device_type_canonical', 'region_name', 'event_type_main']]
        )       # первый девайс, первый регион, первое мероприятие

        df_user_profile = df_user_profile.merge(
            df_first_order,
            how='left',
            on='user_id',
        )       # категории в профиль

        # Переименование добавленных столбцов
        df_user_profile = df_user_profile.rename(columns={
            'device_type_canonical': 'first_device',
            'region_name': 'first_region',
            'event_type_main': 'first_event_type'
        })

        # удаление индекса
        df_user_profile = df_user_profile.reset_index()

        # Бинарный признак `is_two`
        df_user_profile['is_two'] = (df_user_profile['count_order'] >= 2).astype(int)

        # Средняя выручка с билета 'avg_revenue_per_tickets'
        df_total_revenue_and_tickets = df[revenue_filter].groupby('user_id').agg(
            total_revenue=('revenue_rub', 'sum'),
            total_tickets=('tickets_count', 'sum')
        )           # Выручки билета с фильтром revenue_filter
        avg_revenue_per_tickets = df_total_revenue_and_tickets['total_revenue']\
            / df_total_revenue_and_tickets['total_tickets']     
                    # Средняя выручка за билет

        df_user_profile['avg_revenue_per_tickets'] = (
            df_user_profile['user_id'].map(avg_revenue_per_tickets)
        )           # Средняя стоимость билета с учетом фильтра 

        # День недели первой покупки
        weekdays = [
            'Понедельник', 'Вторник', 'Среда', 'Четверг',
            'Пятница', 'Суббота', 'Воскресенье',
        ]
        df_user_profile['day_of_the_week'] = df_user_profile['first_order_ts']\
            .dt.day_of_week\
            .map(dict(enumerate(weekdays)))

        # Категория по количеству покупок 
        df_user_profile['order_bins'] = pd.cut(
            df_user_profile['count_order'],
            bins=[0, 1, 2, 4, float('inf')],
            labels=['1 заказ', '2 заказа', '3–4 заказа', '5 и более'],
        )

        sort_colomn = {
            'user_id': 'Пользователь',
            'first_order_ts': 'Первый заказ',
            'day_of_the_week': 'День недели первого заказа',
            'last_order_ts': 'Последний заказ',
            'first_device': 'Устройство первого заказа',
            'first_region': 'Регион первого заказа',
            'first_event_type': 'Жанр первого мероприятия',
            'count_order': 'Количество заказов',
            'order_bins': 'Группа по количеству заказов',
            'avg_revenue_per_orders': 'Средняя выручка с заказа',
            'avg_revenue_per_tickets': 'Средняя выручка с билета',
            'avg_time_between_order': 'Среднее время между заказами',
            'is_two': 'Совершал ли пользователь 2 и более заказов'
        }

        # Изменение порядка следования столбцов
        df_user_profile = df_user_profile[list(sort_colomn)]

        # Удаление записей с количеством заказов выше 99-го перцентиля
        df_user_profile = df_user_profile[df_user_profile['count_order'] <= 
                                  df_user_profile['count_order'].quantile(0.99)]

        # Удаление записей с средней выручкой с заказа выше 99-го перцентиля
        df_user_profile = df_user_profile.loc[
            df_user_profile['avg_revenue_per_orders'] 
            < df_user_profile['avg_revenue_per_orders'].quantile(0.99)
        ]

        # Вывод
        print("Создан профиль содержащий колонки:")
        for k, v in sort_colomn.items():
            print('- ', k, v)
        print("Размер профилей:", df_user_profile.shape)
        print(f"Уникальных пользователей - {df_user_profile['user_id'].nunique()}")
        print(f"Доля пользователей с повторной покупкой - "
              f"{df_user_profile['is_two'].mean():.2%}", end="\n\n")

        return df_user_profile

    # Анализ
    def profile_analysis(self, df_user_profile):
        print('\nИсследование данных:\n')
        print('1) Данные о сегментах:')
        segments = ['first_event_type', 'first_device', 'first_region']
        percent_format = {"retention": "{:.2%}".format}

        for segment in segments:
            df_profile_segment = df_user_profile.groupby(segment).agg(
                users_count=("user_id", "count"),
                users_share=('user_id', lambda x: (x.count() / 
                                 df_user_profile.shape[0])),
                users_count_ge_two=("is_two", "sum"),
                retention=("is_two", "mean")
            ).sort_values('users_count', ascending=False)

            print(f"Выполнена группировка профилей по колонке {segment}:")
            print(df_profile_segment.head(10).to_string(formatters=percent_format), end="\n\n")

        # Вывод по гипотезам
        print('\n2) Вывод по гипотезам:')
        print("Гипотеза 1:")
        print("""Тип мероприятия влияет на вероятность возврата на Яндекс Афишу: 
пользователи, которые совершили первый заказ на спортивные мероприятия, 
совершают повторный заказ чаще, чем пользователи, оформившие свой первый заказ на концерты.""")
        
        print("\nДоля повторных покупок по типу первого мероприятия:")
        print(
            "Концерты — 62,83%\n"
            "Спортивные мероприятия — 56,43%\n\n"
            "Гипотеза 1 не подтвердилась на исследуемой выборке.\n"
        )

        print("Гипотеза 2:")
        print("""В регионах, где больше всего пользователей посещают мероприятия, 
выше доля повторных заказов, чем в менее активных регионах.\n""")

        top_regions = df_user_profile['first_region'].value_counts().head(2).index
        is_top_region = df_user_profile['first_region'].isin(top_regions)

        print(f"Количество вернувшихся в 2 крупнейших регионах - "
            f"{df_user_profile.loc[is_top_region, 'is_two'].sum()}")
        print(f"Количество вернувшихся в остальных регионах - "
            f"{df_user_profile.loc[~is_top_region, 'is_two'].sum()}")
        print(f"Средняя доля вернувшихся в 2 крупнейших регионах - "
            f"{df_user_profile.loc[is_top_region, 'is_two'].mean():.2%}")
        print(f"Средняя доля вернувшихся в остальных регионах - "
            f"{df_user_profile.loc[~is_top_region, 'is_two'].mean():.2%}")

        print("\nГипотеза 2 подтвердилась на исследуемой выборке.\n")

        # Средняя выручка с билета
        print('\n3) Средняя выручка с билета:')

        users_nreturn = df_user_profile.loc[
            df_user_profile['is_two'] == 0, 'avg_revenue_per_tickets'
        ].dropna()

        users_return = df_user_profile.loc[
            df_user_profile['is_two'] == 1, 'avg_revenue_per_tickets'
        ].dropna()

        
        print(pd.concat([users_nreturn.describe(), 
                        users_return.describe()], 
                        axis=1,
                        keys=['Один заказ', 'Несколько заказов']))

        # Вывод по выручке с билета
        print('\nВывод о средней выручке с билета:')
        print("""Графики различаются разбросом значений и положением пика: 
Пик (один заказ) - близко к нулю;
Центральные значения (один заказ) - 58-303 руб.;
Медиана (один заказ) - 193 руб.;

Пик (несколько заказов) -примерно 200 рублей;
Центральные значения (несколько заказов) - 109-278 руб.;
Медиана (несколько заказов) - 201 руб.;
""")

        # День недели первой покупки
        print('\n4) Влияние дня недели первой покупки:')
        df_segment_week = df_user_profile.groupby('day_of_the_week').agg(
            users_count=('user_id', 'count'),             # Общее число пользователей
            users_count_mult_order=('is_two', 'sum'),     # Число пользователей с повторными покупками
            share_users_mult_order=('is_two', 'mean')     # Доля пользователей повторно вернувшихся
        ).reindex([
            'Понедельник', 'Вторник', 'Среда', 'Четверг',
            'Пятница', 'Суббота', 'Воскресенье',])

        print(df_segment_week)

        # Вывод влияния день недели первой покупки
        print('Вывод влияния день недели первой покупки:')
        print("""
Больше всего первых заказов (3328 профилей) - суббота;
Больше всего повторный заказ (2086 профилей) - суббота;
Топ долей повторных покупок:
    суббота - 63,60%;
    понедельник - 63,87%;
Общая доля по всей выборке с двумя и более заказами - 61,44%
""")
        # Корреляционный анализ количества покупок и признаков пользователя
        print('\n5) Корреляционный анализ количества покупок и признаков пользователя:')

        corr_matrix = df_user_profile[[
            'order_bins',
            'first_device',
            'first_region',
            'first_event_type',
            'avg_revenue_per_orders',
            'avg_revenue_per_tickets',
            'avg_time_between_order',
            'day_of_the_week'
        ]].phik_matrix(interval_cols=[
            'avg_revenue_per_orders', 
            'avg_revenue_per_tickets', 
            'avg_time_between_order',
        ])

        corr_matrix_order_bins= corr_matrix.loc[
            corr_matrix.index != 'order_bins'
        ][['order_bins']].sort_values(by='order_bins', ascending=False)

        print(corr_matrix_order_bins)

        # Связь между признаками профиля пользователя и числом заказов
        print('\nВывод о связи между признаками профиля пользователя и числом заказов:')
        print("""
После разбиение заказов на интервалы связь (по убыванию) числа заказов с:
    - средним интервалом между заказами - 0,43;
    - средней выручкой с заказа - 0,28;
    - средней выручкой с билета - 0,17;
характеристиками первого заказа:
    - регионом мероприятия - 0,098;
    - устройством - 0,043;
    - днем недели заказа - 0,029;
    - типом меропртиятия - 0,026;
""")