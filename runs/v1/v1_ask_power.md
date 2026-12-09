**Питання:** Хто такі power users: візьми топ-5% користувачів за кількістю сесій і порівняй їх з рештою за кількістю сесій, тривалістю, конверсією в платника і виручкою на користувача

**Як рахую:** Агрегуємо сесії та платежі на рівні користувачів, визначаємо поріг топ-5% за кількістю сесій і порівнюємо power users з рештою за середньою кількістю сесій, тривалістю, конверсією в платника та ARPU.

**Припущення:** Power users визначаються за 95-м перцентилем (топ-5%) загальної кількості сесій на користувача.; Враховуються всі зареєстровані користувачі з таблиці registrations.

```python
user_sessions = sessions.groupby('user_id').agg(total_sessions=('session_number', 'count'), total_duration=('duration', 'sum')).reset_index()
user_payments = payments.groupby('user_id').agg(total_revenue=('amount_usd', 'sum')).reset_index()
df = registrations[['user_id']].drop_duplicates().merge(user_sessions, on='user_id', how='left').merge(user_payments, on='user_id', how='left')
df['total_sessions'] = df['total_sessions'].fillna(0)
df['total_duration'] = df['total_duration'].fillna(0)
df['total_revenue'] = df['total_revenue'].fillna(0)
df['is_payer'] = df['total_revenue'] > 0
threshold = df['total_sessions'].quantile(0.95)
df['user_group'] = np.where(df['total_sessions'] >= threshold, 'Power Users (Top 5%)', 'Rest')
result = df.groupby('user_group').agg(user_count=('user_id', 'nunique'), avg_sessions=('total_sessions', 'mean'), avg_duration_sec=('total_duration', 'mean'), conversion_rate=('is_payer', 'mean'), arpu=('total_revenue', 'mean')).reset_index()
result['avg_sessions'] = result['avg_sessions'].round(2)
result['avg_duration_sec'] = result['avg_duration_sec'].round(2)
result['conversion_rate'] = result['conversion_rate'].round(4)
result['arpu'] = result['arpu'].round(2)
```

**Результат:**

|    | user_group           |   user_count |   avg_sessions |   avg_duration_sec |   conversion_rate |   arpu |
|---:|:---------------------|-------------:|---------------:|-------------------:|------------------:|-------:|
|  0 | Power Users (Top 5%) |        10240 |          70.23 |          131572    |            0.1507 |   2.19 |
|  1 | Rest                 |       192142 |           4.1  |            7153.47 |            0.0325 |   0.37 |

**Відповідь:** Power Users (10 240 осіб) демонструють значно вищу залученість: у середньому 70,23 сесії та 131 571,72 сек тривалості проти 4,10 сесій і 7 153,47 сек у решти користувачів (192 142 осіб). Конверсія в платника серед top-5% становить 15,07 % порівняно з 3,25 % у решти групи. Середній дохід на користувача (ARPU) для power users складає $2,19 проти $0,37 у решти.

> Перевірка чисел: підтверджено 10 з 10.