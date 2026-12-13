# Регулярные копии MOEX на NAS

С 13 декабря 2026 года задача Windows `Quantviews MOEX NAS incremental`
запускается по московскому времени вт–сб в 02:10 и через пять минут после
входа владельца. Подходит и заблокированный сеанс. Без входа в Windows
копия откладывается до следующего входа. Пропущенные промежуточные
состояния за несколько дней по отдельности не восстанавливаются.

Задача проверяет последний завершённый `update` из DuckLake, допускает
`ok` и `issues`. После ошибки предусмотрены четыре повтора через 20 минут.
При совпадении версии и запуска с проверенной копией повтор пропускается.
Логи мониторинга Control Center фиксируются отдельно перед копированием.
Изменение базы или других файлов оставляет снимок с меткой `pending`.
Метка `verified` означает, что состав и стабильность источника проверены
и выполнен `restic check`. Полное чтение всех блоков выполняется отдельно.

Каждый снимок содержит полный набор путей, а общие блоки используются
повторно. Копировать нужно весь репозиторий. Автоудаления версий нет.
Старая [полная копия tar](nas-restore.md) остаётся самостоятельной.

**Ключ восстановления** — файл `%LOCALAPPDATA%\Quantviews\MoexBackup\repo.key`.
Сохраните его отдельно в защищённом хранилище владельца. Потеря ключа
закроет доступ к снимкам restic. Не кладите его рядом с архивом или в Git.

## Контроль в PowerShell

```powershell
$homeDir = Join-Path $env:LOCALAPPDATA 'Quantviews\MoexBackup'
$restic = Join-Path $homeDir 'restic_0.20.0_windows_amd64.exe'
$env:RESTIC_REPOSITORY = 'N:\backup\moex-data\restic-v1'
$env:RESTIC_PASSWORD_FILE = Join-Path $homeDir 'repo.key'
Get-ScheduledTaskInfo -TaskName 'Quantviews MOEX NAS incremental'
Get-Content "$homeDir\backup.log" -Tail 8
Get-Content "$homeDir\latest.json"
& $restic snapshots --tag verified
```

Для ручного повтора используйте `Start-ScheduledTask -TaskName 'Quantviews MOEX NAS incremental'`.
После ошибки проверьте доступ к NAS и дату обновления. Путь задачи задан
через UNC. Для установки на новой Windows нужны restic 0.20.0 в закрытом
каталоге выше, ключ, прежнее окружение Python и проверка адреса в
`deploy/topton/nas_incremental.py`. Скрипт `scripts/register_nas_backup.ps1`
отказывается заменять существующую задачу.

## Проверка и восстановление

Вне окна резервирования выполните `& $restic check --read-data`.
Для извлечения снимка в новый каталог на диске с достаточным местом
используйте тот же сеанс PowerShell.

```powershell
$target = Join-Path 'F:\' ('moex-check-' + [guid]::NewGuid())
& $restic restore latest --tag verified --target $target --verify
if ($LASTEXITCODE) { throw 'Ошибка восстановления' }
Get-ChildItem "$target\F"
```

Под `F\moex-data` находятся рабочие файлы. Соседний каталог
`F\moex-stage-*` содержит свежий `catalog.dump`, контрольный `expected.json`,
версию кода и `reports/control-center`. При сборке перенесите служебные
отчёты из этого каталога в восстановленную копию. Дамп загружайте в новую
БД. До её открытия измените корень DuckLake и пути очереди очистки по
[регламенту восстановления](nas-restore.md). Рабочую базу не перезаписывайте.
