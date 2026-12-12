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

## Штатная доставка с 12 декабря 2026 года

Prefect на SOYO поручает Windows Worker почасовую доставку через
`financial-delivery/hourly`. Задача Windows `Quantviews Financial Analytics delivery`
отключена. Не регистрируйте её параллельно с Prefect.

Сверяйте `run_id` и время приёмки шести проектов в `prefect-acceptance.json`.
Квитанция `delivery-receipt.json` подтверждает передачу файлов.
[Проверки и диагностика](../../docs/operations.md) · [Порядок отката](../../deploy/soyo/README.md)
