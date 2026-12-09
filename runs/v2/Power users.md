**Питання:** Хто такі power users: візьми топ-5% користувачів за кількістю сесій і порівняй їх з рештою за кількістю сесій, тривалістю, конверсією в платника і виручкою на користувача

**Як рахую:** Ми визначаємо power users як топ п'ять відсотків користувачів за загальною кількістю сесій та порівнюємо їхні ключові метрики (кількість сесій, тривалість у хвилинах, конверсію та середню виручку) з рештою користувачів.

**Припущення:** Power users визначено за квантилем 0.95 кількості сесій серед усіх активних користувачів у таблиці сесій.; Конверсія рахується як частка користувачів, які здійснили хоча б один платіж.; Виручка на користувача (ARPU) враховує всіх користувачів у відповідній групі (навіть тих, хто нічого не платив).

```python
sessions_agg = sessions.groupby('user_id').agg(total_sessions=('session_number', 'count'), total_duration=('duration', lambda x: x.sum() / 60)).reset_index(); threshold = sessions_agg['total_sessions'].quantile(0.95); sessions_agg['is_power_user'] = sessions_agg['total_sessions'] >= threshold; pay_users = payments[['user_id', 'amount_usd']].drop_duplicates(subset=['user_id']); pay_users['has_paid'] = 1; pay_agg = payments.groupby('user_id')['amount_usd'].sum().reset_index(name='total_amount'); merged = sessions_agg.merge(pay_users[['user_id', 'has_paid']], on='user_id', how='left').merge(pay_agg, on='user_id', how='left'); merged['has_paid'] = merged['has_paid'].fillna(0); merged['total_amount'] = merged['total_amount'].fillna(0); result = merged.groupby('is_power_user').agg(users_count=('user_id', 'count'), avg_sessions=('total_sessions', 'mean'), avg_duration_min=('total_duration', 'mean'), conversion_rate=('has_paid', 'mean'), arpu=('total_amount', 'mean')).round(4).reset_index()
```

**Результат:**

|    | is_power_user   |   users_count |   avg_sessions |   avg_duration_min |   conversion_rate |   arpu |
|---:|:----------------|--------------:|---------------:|-------------------:|------------------:|-------:|
|  0 | False           |        186396 |         4.2914 |            124.674 |            0.0333 | 0.3791 |
|  1 | True            |          9923 |        71.327  |           2229.6   |            0.1515 | 2.211  |

**Відповідь:** Power users (9 923 користувачі) мають у середньому 71,3 сесії та тривалість 2 229,6 хв проти 4,3 сесії й 124,7 хв у решти. Їхня конверсія становить 15,1 %, а ARPU досягає $2,21 проти 3,3 % і $0,38 у звичайних користувачів.

> Перевірка чисел: підтверджено 9 з 9.