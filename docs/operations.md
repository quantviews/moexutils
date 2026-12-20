# MOEX Utils на Windows, SOYO и TOPTON

[Переход на TOPTON](topton-production.md) — проверка полного снимка, отдельная
реплика moex_market для исследований, расхождения и условия переключения.

Время расписаний московское. С 15 декабря 2026 года на TOPTON настроено
[утреннее обновление SNDX для Intelligence Monitor](../deploy/topton/README.md#sndx).
В moex_run36163 регулярно обновляются только IMOEX и RGBITR.

**Для текущей портфельной аналитики используйте Windows.** TOPTON пока
хранит результат отдельного испытания. Для сравнения расчётов на двух
узлах используйте профиль TOPTON в отдельной консоли.

| Где | Что работает | Где смотреть результат |
|---|---|---|
| Windows | Основная база PostgreSQL и DuckLake в `F:\moex-data`. Задача `MOEX data nightly` запускается вт–сб в 00:30 | `logs/update.log`, таблицы `update_runs` и `quality_log` |
| Windows | Проверка `Quantviews MOEX health watch` каждые 10 минут, уведомления владельцу при новых проблемах | `watch-status.json` |
| Windows | [Инкрементальная копия на NAS](nas-incremental.md) вт–сб в 02:10 и при входе пользователя | `%LOCALAPPDATA%\Quantviews\MoexBackup\latest.json` |
| SOYO | Сервер Prefect и Control Center. Задание `financial-delivery/hourly` в пуле `moex-windows` запускается по событиям и в 01:15 и 19:15 МСК | [Financial Analytics](http://soyo.tail51a25f.ts.net:8088/#Financial) и `prefect-acceptance.json` |
| TOPTON | PostgreSQL, SSH-туннель и Worker `moex-topton-01`. Рабочий ночной таймер сюда пока не перенесён | [Pipeline Runs](http://soyo.tail51a25f.ts.net:8088/#Pipelines), пул `moex-topton` |
| Windows, профиль TOPTON | Локальная копия только для чтения в `F:\moex-topton-reader`. Синхронизация вручную по SSH | `current.json`, `lake.REPLICA_INFO` |

## Как выбрать источник

Откройте PowerShell в `F:\Yandex.Disk\FINANCE\moexutils`. Выберите одну команду.

| Задача | Команда |
|---|---|
| Получить доступную версию TOPTON и включить её | `./scripts/use_topton.ps1 -Sync` |
| Открыть уже скачанную копию без сети | `./scripts/use_topton.ps1` |
| Вернуться к обычным настройкам Windows | `./scripts/use_topton.ps1 -Local` |

Запускайте Python из этой же консоли. Уже открытый ноутбук или Streamlit
нужно перезапустить после смены источника. В новой консоли без переменной
`MOEX_READ_REPLICA` действуют обычные настройки. Не задавайте переменную
глобально. Рабочие обновления, включая `update_data.py --check`, записывают
результат в журнал базы и требуют обычного профиля.

Проверка из консоли для обоих профилей

```powershell
@'
from moexutils import lake
print(getattr(lake, 'REPLICA_INFO', None) or 'Обычный профиль')
with lake.session(read_only=True, initialize_if_missing=False) as con:
    print(con.execute("select max(snapshot_id) from ducklake_snapshots('lake')").fetchone())
    print(con.execute("select max(date) from lake.bonds").fetchone())
    print(con.execute("select run_id, mode, finished, status, issues from lake.update_runs order by run_id desc limit 1").fetchone())
'@ | H:/conda/envs/py312/python.exe -X utf8 -
```

Для решения по бумаге отдельно проверьте дату её последней сделки и
свежесть брокерских остатков. Максимальная дата всей таблицы не гарантирует
наличия цены конкретного выпуска. При сравнении с прошлым расчётом сохраняйте
источник и номер снимка, для копии также поле `logical`. После общей версии
36163 одинаковые номера на двух узлах могут означать разные данные.

## Что проверять утром

```powershell
$feed = 'F:\moex-data\reports\control-center\financial-analytics'
Get-ScheduledTaskInfo -TaskName 'MOEX data nightly' |
    Format-List LastRunTime, LastTaskResult, NextRunTime
Get-Content .\logs\update.log -Tail 15 -Encoding UTF8
Get-Content "$feed\prefect-acceptance.json" -Raw | ConvertFrom-Json |
    Format-List generated_at, accepted_at, projects, run_id
Get-Content "$feed\watch-status.json" -Raw | ConvertFrom-Json |
    Format-List checked_at, active
```

1. Проверьте последний ожидаемый запуск вт–сб. В конце журнала найдите
   `===== exit 0` и отдельно прочитайте замечания QC. В воскресенье и
   понедельник штатного запуска в 00:30 нет.
2. Сравните дату облигаций с последней ожидаемой торговой сессией.
   Сверьте статус и число замечаний. При `issues` откройте
   `lake.quality_log` по соответствующему `run_id`. Поле `mode` отличает
   полное обновление от отдельной проверки. Для сравнения двух полных
   обновлений выбирайте строки с `mode = 'update'` и проверяйте дату входов.
3. Проверьте время формирования сводки `generated_at`, приёмку шести
   проектов `accepted_at` и состояние монитора. Учитывайте смещение UTC
   в каждой отметке. Свежая сводка может описывать старые рыночные данные.

## Если что-то пошло не так

| Симптом | Что проверить и как действовать |
|---|---|
| К 01:05 в день запуска нет успешного обновления | Сверьте состояние задачи, начало и конец последней попытки. Перед повтором убедитесь, что процесс уже завершён. Не запускайте одновременно Windows и Prefect на одном хранилище. |
| Нет квитанции до 02:00 или 20:00 МСК | Проверьте `financial-delivery/hourly`, `moex-windows-01` и туннель. Сопоставьте ID запуска с последней квитанцией. Старый таймер доставки Windows оставьте выключенным. |
| Бот молчит | Проверьте `checked_at` и состояние задачи health watch. При выключенной Windows эта проверка тоже остановлена. Пустой список `active` имеет смысл только при свежей отметке. |
| Нет SSH или синхронизация прервалась | Откройте проверенную копию без `-Sync`, проверьте её дату. Если она устарела, перейдите на рабочий профиль. После восстановления связи повторите синхронизацию. |
| Ошибка хеша или типов | Не редактируйте `current.json`. Сверьте версии DuckDB, проверьте место и журнал ошибки. При конфликте используйте `./scripts/use_topton.ps1 -Sync -Folder F:\moex-topton-reader-new` с новым пустым каталогом. |
| После синхронизации даты прежние | `checked_at` в копии показывает время сверки с TOPTON. Для обновления котировок требуется сбор у источника. Активным поставщиком пока остаётся Windows. |

## Перед переносом рабочих заданий

13 декабря рабочая база Windows [восстановлена с NAS на TOPTON](nas-restore.md).
Для moex_market подтверждено восстановление с NAS и включено резервирование.
Полный кандидат со всей историей Windows хранится отдельно. До переключения
нужны проверка после перезагрузки, привязка резервирования к окончательному
каталогу, проверка торговых сессий и согласование переноса.
Для отката сначала остановите нового писателя и сверьте версии.

Подробности находятся в [регламенте SOYO и Windows](../deploy/soyo/README.md),
[инструкции TOPTON](../deploy/topton/README.md) и
[контракте Financial Analytics](control-center-integration.md).
