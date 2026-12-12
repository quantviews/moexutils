# Prefect на SOYO

[Ежедневные проверки](../../docs/operations.md) · [Испытательный узел TOPTON](../topton/README.md)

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

## Windows Worker

Пул `moex-windows` обслуживает один process worker `moex-windows-01`.
Задача Windows `Quantviews Prefect Windows Worker` запускается при загрузке
компьютера в режиме S4U с обычными правами без входа пользователя и выполняет
`H:/conda/envs/py312/pythonw.exe -X utf8 -m moexutils.soyo_worker worker`
из корня moexutils. Для подключения служит отдельный SSH-туннель
с 127.0.0.1:14201 на 127.0.0.1:4200 на SOYO. Для этого нужны работающий
SSH-профиль soyo и подтверждённый ключ хоста. Пул предназначен для доверенных
заданий владельца, поскольку они выполняются с доступом пользователя Windows.

Загрузочный триггер запускает только Worker. Ручная проверка moex-export
и почасовая доставка financial-delivery используют разные задания.
При обрыве SSH процесс наблюдения закрывает Worker и повторяет подключение
через 5, 10, 20, 40 и затем каждые 60 секунд. После трёх минут стабильной
работы задержка сбрасывается. При завершении родителя Windows закрывает
группу дочерних процессов через Job Object. Для этого нужен pywin32 из
дополнения orchestration. При аварии самого процесса наблюдения планировщик
повторяет запуск до 30 раз с интервалом в минуту.

Для перевода прежней задачи без триггеров на автозапуск служит
`scripts/enable_soyo_worker_boot.ps1`. Скрипт выполняется с повышением прав
и сохраняет XML старой задачи в каталоге windows-worker. Проверка
`scripts/test_soyo_worker_recovery.ps1` перезапускает Worker и обрывает
его туннель. Проводить только без активных запусков. Результат проверки
записывается в recovery.json. Прерванные расчёты автоматически не повторяются.

Для ручного запуска остановленной задачи используйте PowerShell.

```powershell
Start-ScheduledTask -TaskName 'Quantviews Prefect Windows Worker'
```

Дождавшись ONLINE, из корня проекта отправьте один запуск без расписания.

```powershell
H:/conda/envs/py312/python.exe -X utf8 -m moexutils.soyo_worker submit
```

Команда выведет ID. Выпуск с SHA-256 и журнал сохраняются в
`F:/moex-data/reports/control-center/windows-worker/runs/<ID>`.
Журнал самого Worker расположен в `windows-worker/worker.log`.
Штатная доставка на SOYO работает независимо. Этот запуск проверяет сбор
эксплуатационной сводки и сохраняет её локально, без повторной публикации.
Для остановки после завершения активных запусков используйте
`Stop-ScheduledTask -TaskName 'Quantviews Prefect Windows Worker'`.

## Почасовая доставка

С 12 декабря 2026 года Prefect запускает `financial-delivery/hourly` в пуле
`moex-windows` каждый час в 26 минут 35 секунд по Москве. Точка входа
`moexutils/soyo_delivery.py:deliver`. Лимит одновременных запусков равен 1.
Прежняя задача Windows `Quantviews Financial Analytics delivery` отключена.
Если её включить, поток Prefect прервётся до публикации. Запуск с задержкой
более 3500 секунд также отклоняется, чтобы не воспроизводить старую очередь.

Штатный издатель сохраняет блокировку delivery.lock. После передачи выпуск
проверяется по SHA-256 всех шести записей в принятом снимке Control Center.
Квитанция `prefect-acceptance.json` в
`F:/moex-data/reports/control-center/financial-analytics` обновляется
только после проверки. При сбое сверить ID запуска с последней квитанцией.

Для отката остановить расписание owner-hourly в Prefect, проверить отсутствие
активной доставки и отменить оставшиеся ожидающие запуски этого задания.
В PowerShell с повышенными правами выполнить
`./scripts/switch_financial_timer.ps1 -Rollback` и проверить время следующего
запуска Windows. Не останавливать весь Worker для отката одного задания.

## Ночной MOEX до переключения

`python -m moexutils.soyo_nightly` регистрирует только ручную проверку
`moex-nightly-check/windows-manual` в пуле moex-windows без расписания.
Повторная команда запускает ту же проверку. Она читает версию DuckLake,
проверяет доступ к файлам и последовательность заголовков последнего запуска
в logs/update.log. Задачи «Журнал» показывают этапы уже прошедшего обновления.
Они не подтверждают правильность корректировок или восстановимость бэкапа.
12.12.2026 запуск 418825c4-d6d3-4cf3-bff3-efebb687e6b5 завершился Completed.

Единственным планировщиком обновления остаётся MOEX data nightly, S4U,
вт–сб 00:30 МСК, предел 25 минут. Копия XML в каталоге windows-worker
под именем nightly-c7f0b679937e44ce92bcb6e5318c9365.xml.
Отдельный шаблон moexutils/nightly_cutover.py не зарегистрирован.
Он требует явного разрешения и отключённой задачи Windows, запускает
update_data.py напрямую с лимитом 25 минут и проверяет новый журнал.
На Linux при передаче роли оператора требуется файл nightly-writer
в MOEX_DATA_ROOT с локальным hostname. Он не проверяет удалённую задачу.
Не создавать его, пока прежний писатель активен. Перед переключением
проверить остановку дерева процессов, резервную копию и версии корпоративных действий.
После согласования следовать плану переноса в docs/control-center.md.

## Уведомления владельца

Отдельная задача Windows `Quantviews MOEX health watch` работает через S4U
каждые 10 минут. Установка один раз из повышенного PowerShell через
`./scripts/register_financial_watch.ps1`. Для диагностики без отправки
запустить `python -X utf8 -m moexutils.financial_watch` без флага --notify.

* Ненулевой код обновления обнаруживается в журнале. Отсутствие успешного
  запуска проверяется с 01:05 МСК по дням расписания Windows.
* Проверяется последнее завершённое задание financial-delivery через туннель.
  Даже без него проверяется возраст сводки по prefect-acceptance.json,
  совпадение SHA-256 и время формирования. Порог 90 минут.
* Проверяются последний QC, признаки stale и gaps, наличие ключевых рядов
  и отставание пересчёта акций. Это не независимая сверка с биржей.
* Файл watch-status.json рядом с квитанцией хранит время проверки и активные
  коды проблем. Новые коды объединяются в одно сообщение. При восстановлении
  код снимается молча. При отсутствии подтверждения отправка повторяется
  на следующей проверке. При потере ответа Telegram возможен дубль.
  Токен и личный чат читаются из локального F:/data/rl/portfolio/.env.
* Если Windows выключена или сам монитор остановлен, отправка невозможна.
  Проверить время watch-status.json и LastTaskResult задачи. Для остановки
  отключить только Quantviews MOEX health watch.
