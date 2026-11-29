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
        print("\nЗагружен файл -'yandex_afisha_data.csv'")
        print(f"Рармер данных: {df.shape}", end='\n\n')
        return df


    # Чтение - курс тенге к рублю
    def load_data_rates(self):
        df_kzt_to_rub = pd.read_csv(
            self.kz_ru_path,
            parse_dates=['data']
        )
        print("\nЗагружен файл - 'final_tickets_tenge_df.csv'")
        print(f"Рармер данных: {df_kzt_to_rub.shape}", end='\n\n')
        return df_kzt_to_rub


    # Предобработка
    def preprocessing(self, df, df_kzt_to_rub):
        print("\nОтчет о обработке данных\n")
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
        print("\nСоздан профиль содержащий колонки:")
        for k, v in sort_colomn.items():
            print('- ', k, v)
        print("Размер:", df_user_profile.shape)
        print(f"Уникальных пользователей - {df_user_profile['user_id'].nunique()}")
        print(f"Доля пользователей с повторной покупкой - "
              f"{df_user_profile['is_two'].mean():.2%}", end="\n\n")

        return df_user_profile


    # Анализ
    def profile_analysis(self, df_user_profile):
        print('\nОтчет о данных:\n')
        
        # Гипотезы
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

        # Гипотеза 1
        print("Гипотеза 1:")
        print("""Тип мероприятия влияет на вероятность возврата на Яндекс Афишу: 
пользователи, которые совершили первый заказ на спортивные мероприятия, 
совершают повторный заказ чаще, чем пользователи, оформившие свой первый заказ на концерты.""")

        share_of_concert = df_user_profile.loc[
            df_user_profile["first_event_type"] == "концерты", "is_two"
        ].mean()
        share_of_sport = df_user_profile.loc[
            df_user_profile["first_event_type"] == "спорт", "is_two"
        ].mean()

        print("\nДоля повторных покупок по типу первого мероприятия:")
        print(
            f"Концерты - {share_of_concert:.2%}",
            f"Спортивные мероприятия - {share_of_sport:.2%}", sep="\n", end="\n\n"
        )
        if share_of_concert >= share_of_sport:
            print(f"Гипотеза 1 не подтвердилась в исследуемой выборке.\n")
        else:
            print(f"Гипотеза 1 подтвердилась в исследуемой выборке.\n")

        # Гипотеза 2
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

        if df_user_profile.loc[is_top_region, 'is_two'].mean()\
            <= df_user_profile.loc[~is_top_region, 'is_two'].mean():
            print(f"\nГипотеза 2 не подтвердилась в исследуемой выборке.\n")
        else:
            print(f"\nГипотеза 2 подтвердилась в исследуемой выборке.\n")


        # Средняя выручка с билета
        print('\n3) Средняя выручка с билета:')

        users_nreturn = df_user_profile.loc[
            df_user_profile['is_two'] == 0, 'avg_revenue_per_tickets'
        ].dropna()

        users_return = df_user_profile.loc[
            df_user_profile['is_two'] == 1, 'avg_revenue_per_tickets'
        ].dropna()

        avg_revenue_per_ticket_desctibe_for_group = pd.concat(
            [users_nreturn.describe(), 
            users_return.describe()], 
            axis=1,
            keys=['Один заказ', 'Несколько заказов']
        )

        print(avg_revenue_per_ticket_desctibe_for_group)

        
        # Вывод по выручке с билета
        print('\nВывод о средней выручке с билета:')
        print("Графики различаются разбросом значений и положением пика:")
        print("- Один заказ:")
        print("  Центральные значения (50%) - ",
              users_nreturn.quantile(0.25).round(2), "-", 
              users_nreturn.quantile(0.75).round(2), "руб.")
        print("  Медиана - ", users_nreturn.quantile(0.50).round(2), "руб.")
        print("- Несколько заказов:")
        print("  Центральные значения (50%) - ",
                users_return.quantile(0.25).round(2), "-", 
                users_return.quantile(0.75).round(2), "руб.")
        print("  Медиана - ", users_return.quantile(0.50).round(2), "руб.")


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
        
        # Вывод влияния деня недели первой покупки
        print('\nВывод влияния деня недели первой покупки:')

        print("Самый популярный день недели первых заказов среди пользователей",
                f"({df_segment_week['users_count'].max()} профилей) - ",
                *df_segment_week[df_segment_week['users_count'] ==
                                df_segment_week['users_count'].max()].index.tolist(), ";"
        )
        print("Самый популярный первых заказов пользователей с несколькими покупками",
                f"({df_segment_week['users_count_mult_order'].max()} профилей) - ",
                *df_segment_week[df_segment_week['users_count_mult_order'] ==
                df_segment_week['users_count_mult_order'].max()].index.tolist(), ";"
        )
        print("Два дня с наибольшей долей повторных покупателей")
        for day, value in (df_segment_week["share_users_mult_order"].nlargest(2)).items():
            print(f"- {day} - {value:.4f}")
        print('Общая доля по всей выборке с двумя и более заказами', 
              f"{df_user_profile['is_two'].mean():.4f}")

        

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
        print(
            f"После разбиение заказов на интервалы связь (по убыванию) числа заказов с:",
            f"  - средним интервалом между заказами - "
            f"{corr_matrix_order_bins.loc['avg_time_between_order', 'order_bins']:.2%}",
            f"  - средней выручкой с заказа - "
            f"{corr_matrix_order_bins.loc['avg_revenue_per_orders', 'order_bins']:.2%}",
            f"  - средней выручкой с билета - "
            f"{corr_matrix_order_bins.loc['avg_revenue_per_tickets', 'order_bins']:.2%}",
            f"характеристиками первого заказа:",
            f"  - регионом мероприятия - "
            f"{corr_matrix_order_bins.loc['first_region', 'order_bins']:.2%}",
            f"  - устройством - "
            f"{corr_matrix_order_bins.loc['first_device', 'order_bins']:.2%}",
            f"  - днем недели заказа - "
            f"{corr_matrix_order_bins.loc['first_event_type', 'order_bins']:.2%}",
            f"  - типом меропртиятия - "
            f"{corr_matrix_order_bins.loc['day_of_the_week', 'order_bins']:.2%}",
            sep="\n"
        )
