"""Run using the private runtime from ~/moex-trial. No market data retained."""
import pathlib
import tempfile

import duckdb
import polars
import prefect
import pyarrow
import requests


@prefect.flow(name='topton-market-probe', persist_result=False, retries=0)
def probe():
    print('Versions', prefect.__version__, duckdb.__version__, polars.__version__, pyarrow.__version__)
    response = requests.get('https://iss.moex.com/iss/engines.json', timeout=15, verify='moex.pem')
    response.raise_for_status()
    rows = response.json()['engines']['data']
    if not rows:
        raise RuntimeError('Empty MOEX response')
    with tempfile.TemporaryDirectory(dir='.') as folder:
        path = pathlib.Path(folder).resolve().as_posix().replace("'", "''")
        with duckdb.connect() as c:
            c.execute('INSTALL ducklake; INSTALL postgres; LOAD ducklake; LOAD postgres')
            c.execute(f"ATTACH 'ducklake:{path}/probe.ducklake' AS trial (DATA_PATH '{path}/lake/')")
            c.execute("create table trial.test as select ? as n", [len(rows)])
            c.execute('detach trial')
            c.execute(f"ATTACH 'ducklake:{path}/probe.ducklake' AS trial (READ_ONLY)")
            if c.execute('select n from trial.test').fetchone()[0] != len(rows):
                raise RuntimeError('DuckLake readback mismatch')
    return len(rows)


if __name__ == '__main__':
    print('ISS engines:', probe())
