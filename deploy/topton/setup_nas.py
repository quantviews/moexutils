#!/usr/bin/env python3
"""Configure the private SMB remote locally on TOPTON. Never log the credentials."""
from getpass import getpass
import os
from pathlib import Path
import subprocess
import tempfile

ops = Path('/data/moex/ops')
binary = ops/'tools/usr/bin/rclone'
config = ops/'nas.conf'
os.umask(0o077)
if config.exists():
    raise FileExistsError('Refusing to overwrite NAS configuration')
if not os.isatty(0) or not os.isatty(2):
    raise SystemExit('Interactive terminal required')
print('TOPTON — доступ к NAS 192.168.1.40, папка data/backup/moex-data')
print('Используйте учётную запись NAS с правами чтения и записи в этой папке.')
name = input('Пользователь NAS: ').strip()
password = getpass('Пароль NAS (ввод скрыт): ')
if not name or not password or any(c in name for c in '\r\n[]='):
    raise ValueError('Invalid input')
encoded = subprocess.check_output([binary, 'obscure', '-'], input=password, text=True).strip()
with tempfile.NamedTemporaryFile(mode='w', dir=ops, encoding='utf8') as f:
    f.write(f'[nas]\ntype = smb\nhost = 192.168.1.40\nuser = {name}\npass = {encoded}\n')
    f.flush()
    subprocess.run([binary, '--config', f.name, 'lsf', 'nas:data/backup/moex-data',
                    '--max-depth=1','--retries=1','--low-level-retries=1'],
                   check=True, stdout=subprocess.DEVNULL, timeout=30)
    os.link(f.name, config)
print('NAS подключён. Можно закрыть окно.')
