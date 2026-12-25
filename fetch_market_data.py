"""Download private QQQ/SPY daily historical prices via Alpaca's data-only API.

Paper-account keys are entered locally through hidden prompts. The script issues
only GET requests to the fixed market-data endpoint; it cannot place any order.
Do not publish credentials, raw provider data, or derived proprietary datasets.
"""

import csv
import getpass
import hashlib
import json
import math
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path


ENDPOINT = "https://data.alpaca.markets/v2/stocks/bars"
SYMBOLS = ("QQQ", "SPY")
PARAMETERS = {"symbols": ",".join(SYMBOLS), "timeframe": "1Day", "start": "2018-01-01T00:00:00Z",
              "end": "2026-12-01T00:00:00Z", "feed": "iex", "adjustment": "all", "limit": 10000, "sort": "asc"}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("Redirect refused; no credentials forwarded")


def fetch_bars(key, secret, opener=None, max_pages=20):
    if not key or not secret:
        raise ValueError("Both paper-account API credentials are required")
    if opener is None:
        opener=urllib.request.build_opener(NoRedirect())
    bars = {symbol: {} for symbol in SYMBOLS}
    page_token, seen_tokens, pages = None, set(), 0
    for _ in range(max_pages):
        query = dict(PARAMETERS)
        if page_token:
            query["page_token"] = page_token
        request=urllib.request.Request(ENDPOINT+"?"+urllib.parse.urlencode(query), method="GET",
                                       headers={"APCA-API-KEY-ID":key,"APCA-API-SECRET-KEY":secret,"Accept":"application/json"})
        try:
            with opener.open(request,timeout=30) as response:
                raw=response.read(15_000_001)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"Market data request failed (HTTP {error.code}). Check paper-account key, free IEX entitlement and connectivity.") from None
        except (OSError, urllib.error.URLError) as error:
            raise RuntimeError(f"Market data service unreachable ({type(error).__name__}).") from None
        if len(raw)>15_000_000:
            raise ValueError("Data response exceeded size limit")
        result=json.loads(raw)
        if not isinstance(result,dict) or not isinstance(result.get("bars"),dict):
            raise ValueError("Unexpected market-data response structure")
        pages+=1
        for symbol, series in result["bars"].items():
            if symbol not in bars or not isinstance(series,list):
                raise ValueError("Unexpected symbol or series")
            for bar in series:
                # US daily bars start at midnight New York time, which is on the same UTC calendar date.
                day=date.fromisoformat(bar["t"][:10]).isoformat()
                close=float(bar["c"])
                if day in bars[symbol]:
                    raise ValueError(f"Duplicate daily bar for {symbol} on {day}")
                if not math.isfinite(close) or close<=0:
                    raise ValueError(f"Invalid close for {symbol} on {day}")
                bars[symbol][day]=close
        page_token=result.get("next_page_token")
        if not page_token:
            return bars,pages
        if not isinstance(page_token,str) or page_token in seen_tokens:
            raise ValueError("Unexpected or repeated pagination token")
        seen_tokens.add(page_token)
    raise RuntimeError("Page limit reached; refusing incomplete data")


def write_private_panel(bars,pages,output):
    panel=Path(output)
    metadata=panel.with_suffix(".metadata.json")
    if panel.exists() or metadata.exists():
        raise FileExistsError("Existing data or metadata would be overwritten; move old file if intentionally refreshing")
    common=sorted(set(bars["QQQ"]).intersection(bars["SPY"]))
    if len(common)<750:
        raise ValueError(f"Insufficient aligned daily data: {len(common)} observations")
    panel.parent.mkdir(parents=True,exist_ok=True)
    with panel.open("x",newline="",encoding="utf-8") as file:
        writer=csv.writer(file)
        writer.writerow(["date",*SYMBOLS])
        for day in common:
            writer.writerow([day,*(bars[symbol][day] for symbol in SYMBOLS)])
    info={"provider":"Alpaca Market Data API","endpoint":ENDPOINT,"query":PARAMETERS,
          "retrieved_at_utc":datetime.now(timezone.utc).isoformat(),"pages":pages,"raw_counts":{s:len(bars[s]) for s in SYMBOLS},
          "aligned_observations":len(common),"unmatched_dates_excluded":{s:len(bars[s])-len(common) for s in SYMBOLS},
          "first_date":common[0],"last_date":common[-1],"sha256":hashlib.sha256(panel.read_bytes()).hexdigest(),
          "usage":"Private authorized research only; IEX-sourced adjusted ETF bars, not NQ/ES futures data; no redistribution or trade execution."}
    with metadata.open("x",encoding="utf-8") as file:
        json.dump(info,file,indent=2)
        file.write("\n")
    return info


def main():
    root=Path(__file__).resolve().parent
    print("Enter PAPER account credentials locally. Input is hidden; nothing is saved or printed.")
    key=getpass.getpass("Paper API Key ID: ").strip()
    secret=getpass.getpass("Paper API Secret Key: ").strip()
    try:
        bars,pages=fetch_bars(key,secret)
        info=write_private_panel(bars,pages,root/"data"/"private"/"alpaca_qqq_spy.csv")
    except (RuntimeError,ValueError,OSError) as error:
        print(f"Download stopped: {error}")
        return 1
    finally:
        key=secret=None
    print(f"Downloaded {info['aligned_observations']} aligned daily observations ({info['first_date']} to {info['last_date']}).")
    print("Private CSV and provenance saved under data/private/. No orders submitted.")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
