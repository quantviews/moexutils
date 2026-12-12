"""Manual read-only smoke run against the release already received by SOYO."""
import hashlib
import json
import os
from pathlib import Path
import re

os.environ.update(PREFECT_API_URL="http://127.0.0.1:4200/api",
                  PREFECT_SERVER_EPHEMERAL_ENABLED="false",
                  PREFECT_HOME=str(Path.home() / "prefect-finance/state"))

from prefect import flow  # noqa: E402


@flow(name="financial-feed-integrity", flow_run_name="Financial Analytics · проверка выпуска",
      retries=0, persist_result=False, log_prints=False)
def check_feed():
    folder = Path.home() / "control-center/feeds/financial-analytics"
    pointer = json.loads((folder / "latest.json").read_bytes())
    digest = pointer["sha256"]
    if not re.fullmatch("[a-f0-9]{64}", digest) or pointer["result_ref"] != f"result-{digest}.json":
        raise ValueError("Invalid pointer")
    raw = (folder / pointer["result_ref"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Release checksum mismatch")
    doc = json.loads(raw)
    if (doc["source_id"] != "financial_analytics" or doc["audience"] != "owner"
            or doc["generated_at"] != pointer["generated_at"] or len(doc["records"]) != 6
            or len({r["project_id"] for r in doc["records"]}) != 6):
        raise ValueError("Unexpected release metadata")
    return len(doc["records"])


if __name__ == "__main__":
    state = check_feed(return_state=True)
    print(state.state_details.flow_run_id, state.name, state.result())
