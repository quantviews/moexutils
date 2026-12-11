# Передача Financial Analytics

Producer: `python -m moexutils.control_center --output <folder>`.
Contract: [`contracts/financial-analytics.schema.json`](../../contracts/financial-analytics.schema.json).
Consumer: `quantviews/control-center`, локальный модуль `financial.load`.
ID сверяются с Infrastructure, а не назначаются заново.

Локальный проверенный экспорт:
`F:/moex-data/reports/control-center/financial-analytics/latest.json`.
Проверка в окружении Control Center:

```python
from pathlib import Path
import json
from financial import load

inventory = json.loads(Path('../infrastructure/inventory/projects.yaml').read_text(encoding='utf-8-sig'))
rows, observed_at = load(Path('F:/moex-data/reports/control-center/financial-analytics'), inventory)
assert len(rows) == 6
```

Для локальной сборки существующего портала задать `FINANCIAL_ANALYTICS_EXPORT`.
`build.py --sources F:/Dropbox/marcel --output <private-snapshot.json>` использует
реальные результаты. Остальные отсутствующие источники могут дать exit 3; это
не свидетельствует об ошибке Financial Analytics — проверять состояние источника.

Серверный consumer ожидает `~/control-center/feeds/financial-analytics/latest.json`.
Передавать сначала **только** указанный result-файл, проверить SHA на стороне
получателя, затем атомарно переключать указатель. Старые выпуски сохранять.
Не отправлять рыночные таблицы, pgpass, .env, журналы или приватный portfolio workspace.
Права каталога owner-only. После установки проверенного consumer можно выполнить
`python3 ~/control-center/current/refresh.py --only financial_analytics`.
Это разовое чтение, не изменение расписания.

Проверенный локальный consumer содержит `financial.py`, совпадающую схему,
подключения в `adapters.py` и `refresh.py`, раздел Financial Analytics в `web/app.js`.
При последующей проверке 09.12.2026 серверный release `release.J6miNQDo` уже содержал
адаптер. Реальная доставка через `python -m moexutils.control_center_delivery`
проверена: HTTP 200 и шесть принятых записей. Расписание доставки устанавливается
отдельным `scripts/register_control_center_delivery.ps1` с S4U; успешная ручная
доставка сама по себе не подтверждает регистрацию задачи Windows.

Обновление 11.12.2026: существующая задача переведена на S4U и успешно выполнена
в 11:07:10 МСК (exit 0). Она запускает `scripts/publish_financial_control_center.py`
каждый час в :26:35. Квитанция находится в `delivery-receipt.json`; серверная
приёмка шести записей с тем же SHA подтверждена отдельно. Повторно устанавливать
задачу или заменять её расписанием :47 не требуется.
