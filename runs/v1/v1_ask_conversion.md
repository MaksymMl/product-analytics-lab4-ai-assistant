**Питання:** Яка частка нових користувачів кожної платформи зробила хоча б один платіж?

**Як рахую:** Для кожної платформи розраховуємо загальну кількість зареєстрованих користувачів та кількість тих із них, хто здійснив хоча б один платіж, після чого обчислюємо їхню частку.

**Припущення:** Усі користувачі з таблиці registrations вважаються новими користувачами.

```python
payers = payments['user_id'].drop_duplicates()
reg = registrations[['user_id', 'app']].drop_duplicates()
reg['is_payer'] = reg['user_id'].isin(payers)
result = reg.groupby('app').agg(total_users=('user_id', 'nunique'), paying_users=('is_payer', 'sum')).reset_index()
result['payer_share'] = (result['paying_users'] / result['total_users']).round(4)
result = result.sort_values(by='payer_share', ascending=False)
```

**Результат:**

|    | app     |   total_users |   paying_users |   payer_share |
|---:|:--------|--------------:|---------------:|--------------:|
|  0 | android |          1260 |            153 |        0.1214 |
|  1 | desktop |          3539 |            254 |        0.0718 |
|  2 | ios     |          8836 |            392 |        0.0444 |
|  3 | mobile  |        188744 |           6982 |        0.037  |
|  4 | unknown |             3 |              0 |        0      |

**Відповідь:** Частка платників є найвищою серед нових користувачів Android – 12,14 % (153 з 1260) та Desktop – 7,18 % (254 з 3539). На iOS вона становить 4,44 % (392 з 8836), на Mobile – 3,70 % (6982 з 188744), а для платформи Unknown дорівнює 0,00 % (0 з 3).

> Перевірка чисел: підтверджено 13 з 13.