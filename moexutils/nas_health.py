"""Read-only NAS backup status for the owner Financial Analytics feed."""
from datetime import datetime, time, timedelta, timezone
import json
import re

TASK = 'Quantviews MOEX NAS incremental'
MSK = timezone(timedelta(hours=3))
MESSAGES = {
    'verified': 'Копия проверена',
    'running': 'Идёт копирование',
    'disabled': 'Задача отключена. Проверьте планировщик Windows',
    'unknown': 'Статус задачи недоступен. Проверьте планировщик Windows',
    'failed': 'Последний запуск завершился ошибкой. Проверьте журнал и доступ к NAS',
    'overdue': 'Копия просрочена. Проверьте вход в Windows и результат ночного сбора',
    'missing': 'Нет подтверждения копирования. Проверьте журнал restic',
    'invalid': 'Не удалось проверить квитанцию restic',
    'stuck': 'Копирование идёт более четырёх часов. Проверьте журнал',
}


def due(now):
    # Allow two hours for the 02:10 run and its retries.
    day = now.date() if now.time() >= time(4, 10) else now.date() - timedelta(days=1)
    while day.weekday() not in range(1, 6):
        day -= timedelta(days=1)
    return day


def observe(path, tasks, now):
    now = now.astimezone(MSK)
    result = dict(expected_update=due(now).isoformat())
    try:
        doc = json.loads(path.read_text(encoding='utf-8-sig'))
        verified = datetime.fromisoformat(doc['verified_at'])
        run = datetime.fromisoformat(doc['run_id'])
        if run.tzinfo is None:
            run = run.replace(tzinfo=MSK)
        if (verified.tzinfo is None or not run <= verified <= now
                or not re.fullmatch('[a-f0-9]{64}', doc['snapshot'])
                or any(type(doc[k]) is not int or doc[k] <= 0 for k in ('files', 'version'))):
            raise ValueError('Bad backup receipt')
        result.update(verified_at=verified.astimezone(MSK).isoformat(),
                      source_date=run.astimezone(MSK).date().isoformat(),
                      version=doc['version'], files=doc['files'], snapshot=doc['snapshot'][:8])
        state = 'overdue' if result['source_date'] < result['expected_update'] else 'verified'
    except FileNotFoundError:
        state = 'missing'
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        state = 'invalid'
    matches = [t for t in tasks if t.get('name') == TASK]
    if len(matches) != 1:
        state = 'unknown'
    else:
        task = matches[0]
        try:
            last = datetime.fromisoformat(task['last_attempt']) if task.get('last_attempt') else None
            if task['state'] == 'Disabled':
                state = 'disabled'
            elif task['state'] == 'Running':
                state = 'stuck' if last and now-last > timedelta(hours=4) else 'running'
            elif task['state'] != 'Ready':
                state = 'unknown'
            elif task['last_result'] != 0 and last and ('verified_at' not in result or last > verified):
                state = 'failed'
        except (ValueError, KeyError, TypeError):
            state = 'unknown'
    return dict(result, status=state)


def attach(record, path, tasks, now):
    info = observe(path, tasks, now)
    record['details']['nas_backup'] = info
    record['schedules'].extend(t for t in tasks if t.get('name') == TASK)
    status = info['status']
    text = 'Резервирование на NAS · ' + MESSAGES[status]
    if 'verified_at' in info:
        when = datetime.fromisoformat(info['verified_at'])
        text += (f". Последняя проверка {when:%d.%m.%Y %H:%M} МСК · "
                 f"сбор {info['source_date']} · DuckLake {info['version']} · "
                 f"restic {info['snapshot']} · {info['files']:,} файлов".replace(',', ' '))
    if status == 'overdue':
        text += '. Ожидается сбор за ' + info['expected_update']
    record['details'].setdefault('review_notes', []).insert(0, text)
    if status not in ('verified', 'running'):
        record['quality']['status'] = 'warning'
        record['quality']['findings'].append('nas_backup_' + status)
        if record['state'] == 'ok':
            record['state'] = 'degraded'
