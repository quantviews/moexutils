# Prefect на SOYO

С 12.12.2026 пользовательская служба `quantviews-prefect.service` обслуживает
локальный API и UI на 127.0.0.1:4200. У пользователя SOYO включён Linger.
Для одного серверного процесса используется SQLite в
`~/prefect-finance/state/prefect.db`. База сохраняется при перезапуске.
Резервная копия на другом узле в рамках этого развёртывания не создавалась.

## Проверка

В [Pipeline Runs](http://soyo.tail51a25f.ts.net:8088/#Pipelines) видны
активные и завершённые запуски, следующий запланированный запуск и workers.
Control Center опрашивает API локально через существующий refresh.
Управление через портал не включено. Для доступа к интерфейсу Prefect
с рабочей машины откройте туннель и перейдите на http://127.0.0.1:14200/

```powershell
ssh -N -L 127.0.0.1:14200:127.0.0.1:4200 soyo
```

На SOYO можно проверить службу и вручную запустить проверку хеша
последней принятой сводки. Она не пересчитывает модели и не загружает позиции.

```sh
systemctl --user status quantviews-prefect
curl -fsS http://127.0.0.1:4200/api/health
cd ~/prefect-finance
runtime/bin/python check_financial_feed.py
python3 ~/control-center/current/refresh.py --only prefect
```

## Воспроизведение

Скопируйте содержимое этого каталога в приватный каталог
`~/prefect-finance` на SOYO. Для чистой установки используются Linux x86_64,
Python 3.12 и uv. Версии FastAPI, Starlette и SQLAlchemy закреплены после
проверки запуска Prefect 3.7.0. С более новой FastAPI импорт API падал на min_items.

```sh
umask 077
cd ~/prefect-finance
mkdir -p state ~/.config/systemd/user
./uv venv --python /usr/bin/python3 venv
./uv pip sync --python venv/bin/python requirements.lock
ln -s venv runtime
install -m 600 quantviews-prefect.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now quantviews-prefect
```

Конфигурация `~/control-center/feeds/prefect.json` для закрытого режима

```json
{"api_url":"http://127.0.0.1:4200/api","mode":"loopback-only"}
```

При откате остановить только новую службу командой
`systemctl --user disable --now quantviews-prefect`, убрать конфигурацию
источника и при необходимости вернуть предыдущий релиз портала под install.lock.
Состояние и историю сохранить. Сервер не создаёт расписаний финансовых расчётов.
