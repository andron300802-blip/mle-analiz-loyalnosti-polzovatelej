import os

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import URL, create_engine

# SQL-запрос
query = """
SELECT
    p.user_id,
    p.device_type_canonical,
    p.order_id,
    p.created_dt_msk AS order_dt,
    p.created_ts_msk AS order_ts,
    p.currency_code,
    p.revenue,
    p.tickets_count,
    EXTRACT(DAY FROM (
        p.created_dt_msk - LAG(p.created_dt_msk) OVER (
            PARTITION BY p.user_id
            ORDER BY p.created_dt_msk
        )
    )) AS days_since_prev,
    p.event_id,
    e.event_name_code AS event_name,
    p.service_name,
    e.event_type_main,
    r.region_name,
    c.city_name
FROM afisha.purchases p
LEFT JOIN afisha.events e USING (event_id)
LEFT JOIN afisha.city c ON e.city_id = c.city_id
LEFT JOIN afisha.regions r ON c.region_id = r.region_id
WHERE p.device_type_canonical IN ('mobile', 'desktop')
  AND e.event_type_main != 'фильм'
ORDER BY p.user_id
"""

# Загрузка базы и сохранение
def export_orders(path):
    load_dotenv(".env")

    db_url = URL.create(
        drivername="postgresql+psycopg2",
        username=os.environ["DB_USER"],
        password=os.environ["DB_PWD"],
        host=os.environ["DB_HOST"],
        port=int(os.environ["DB_PORT"]),
        database=os.environ["DB_NAME"],
    )

    engine = create_engine(db_url)

    try:
        df_raw = pd.read_sql_query(query, con=engine)
    finally:
        engine.dispose()

    os.makedirs("data", exist_ok=True)                      # Создать data, если она отсутствует
    df_raw.to_csv(path, index=False)
    print(f"Выполнено подключение к базе данных",
          f"CSV-файл загружен по пути: {path}", sep="\n", end="\n\n")