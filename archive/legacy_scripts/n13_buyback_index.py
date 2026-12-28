import json
import sys
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from n13_minute_phase import log
import n13_peer_partition as src

OUT = src.ROOT / "independent500_5579"
URL = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
KEY = "首次回购"


def fetch(year, page, path):
    params = dict(
        pageNum=page,
        pageSize=30,
        column="szse",
        tabName="fulltext",
        plate="",
        stock="",
        searchkey=KEY,
        secid="",
        category="",
        trade="",
        seDate=f"{year}-01-01~{year}-12-31",
        sortName="",
        sortType="",
        isHLtitle="false",
    )
    req = Request(
        URL,
        data=urlencode(params).encode(),
        headers={
            "Referer": "https://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search",
            "Accept": "application/json",
        },
    )
    with urlopen(req, timeout=9) as response:
        assert response.status == 200
        data = response.read(1000000)
    assert len(data) < 1000000
    with path.open("xb") as f:
        f.write(data)
    reply = json.loads(data)
    assert reply["totalRecordNum"] == reply["totalAnnouncement"] >= 0
    log(year, page, reply["totalRecordNum"], src.sha(path))
    return reply


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(dict(url=URL, keyword=KEY, limit=10, script=src.sha(Path(__file__))))
    )
    for year in range(2016, 2026):
        result = fetch(year, 1, OUT / f"{year}.json")
        rows = result["announcements"] or []
        assert len(rows) == min(30, result["totalRecordNum"])
        log(year, len(rows), sum(KEY in x["announcementTitle"] for x in rows))
        if year < 2025:
            time.sleep(1.4)
