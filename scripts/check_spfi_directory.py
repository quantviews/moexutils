"""Print selected public SPFI directory metadata only. No quotes, login or local archive."""
import json
from datetime import date, datetime, timezone
from hashlib import sha256

from moexutils import iss

URL = iss.ISS_URL + "/sdfi/curves.json"
CODES = {"RUB-IRS-KEYQTE", "RUB-IRS-KEYRTE", "RUB-IRS-KEYRATE", "RUB-OIS-RUONIA",
         "RUB-OIS-RUOQTE", "RUB-OLD-IRSKEY", "RUB-OLD-OISRUO"}


def select_curves(block):
    fields = ("curveid", "date_from", "date_till", "unit", "title", "methodology")
    result = {}
    for row in block["data"]:
        item = dict(zip(block["columns"], row, strict=True))
        code = item["curveid"]
        if code not in CODES:
            continue
        if code in result or date.fromisoformat(item["date_from"]) > date.fromisoformat(item["date_till"]):
            raise ValueError(f"Duplicate or invalid range for {code}")
        result[code] = {field: item[field] for field in fields}
    if not result:
        raise ValueError("No matching SPFI codes. Check the directory schema.")
    return [result[code] for code in sorted(result)]


def main():
    with iss.make_session() as session:
        response = session.get(URL, allow_redirects=False)
        response.raise_for_status()
        if response.status_code != 200 or "json" not in response.headers.get("Content-Type", ""):
            raise ValueError("No public directory response")
        block = response.json()["curves"]
        selected = select_curves(block)
        print(json.dumps(dict(url=URL, checked_at=datetime.now(timezone.utc).isoformat(),
                              sha256=sha256(response.content).hexdigest(),
                              directory_size=len(block["data"]), curves=selected,
                              absent_codes=sorted(CODES - {r['curveid'] for r in selected})),
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
