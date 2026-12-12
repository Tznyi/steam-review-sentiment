"""Collect Steam reviews for one game, one language at a time, into Parquet.

Usage:
    python collect_reviews.py --appid 553850 --language english --max 5000
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
FILTER_RECENT = 1      # Recent: paging eventually returns an empty list
PURCHASE_ALL = 1       # include non-Steam purchases (more data)
MAX_RETRIES = 5


def fetch_page(session: requests.Session, appid: int, language: str, cursor: str) -> dict:
    """Fetch one page of reviews. Retries on 429 and 5xx with exponential backoff."""
    params = {
        "appid": appid,
        "filter": FILTER_RECENT,
        "languages": [language],
        "purchase_type": PURCHASE_ALL,
        "num_per_page": 100,
        "cursor": cursor,
    }
    for attempt in range(MAX_RETRIES):
        resp = session.get(URL, params={"input_json": json.dumps(params)}, timeout=30)
        if resp.status_code == 200:
            body = resp.json()
            return body.get("response", body)  # service APIs usually wrap results in "response"
        if resp.status_code == 429 or resp.status_code >= 500:
            wait = 2 ** attempt
            print(f"HTTP {resp.status_code}, retrying in {wait}s")
            time.sleep(wait)
            continue
        resp.raise_for_status()  # 4xx other than 429: a bug in our request, fail loudly
    raise RuntimeError(f"Gave up after {MAX_RETRIES} retries at cursor {cursor!r}")


def to_row(r: dict) -> dict:
    """Keep only the fields we need; flatten the author block."""
    author = r.get("author", {})
    return {
        "review_id": str(r["recommendationid"]),
        "language": r.get("language"),
        "text": r.get("review", ""),
        "label": int(r.get("voted_up", False)),          # 1 = positive, 0 = negative
        "created": pd.to_datetime(r.get("timestamp_created"), unit="s", utc=True),
        "votes_up": r.get("votes_up", 0),
        "playtime_at_review_min": author.get("playtime_at_review", 0),
        "early_access": r.get("written_during_early_access", False),
        "received_for_free": r.get("received_for_free", False),
    }


def collect(appid: int, language: str, max_reviews: int, delay: float = 1.0) -> pd.DataFrame:
    rows, seen, cursor = [], set(), "*"
    with requests.Session() as session:
        while len(rows) < max_reviews:
            page = fetch_page(session, appid, language, cursor)
            reviews = page.get("reviews", [])
            if not reviews:
                break                                    # end of data
            for r in reviews:
                rid = str(r["recommendationid"])
                if rid not in seen:                      # pages can overlap: dedupe
                    seen.add(rid)
                    rows.append(to_row(r))
            next_cursor = page.get("cursor")
            if not next_cursor or next_cursor == cursor:
                break                                    # cursor stopped moving: avoid infinite loop
            cursor = next_cursor
            print(f"{language}: {len(rows)} reviews")
            time.sleep(delay)                            # be polite; keyless calls share a rate limit
    return pd.DataFrame(rows[:max_reviews])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--appid", type=int, required=True)
    p.add_argument("--language", default="english")
    p.add_argument("--max", type=int, default=5000)
    p.add_argument("--out", default="data/raw")
    args = p.parse_args()

    df = collect(args.appid, args.language, args.max)
    out = Path(args.out) / f"{args.appid}_{args.language}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Saved {len(df)} rows to {out}")
    if len(df):
        print(df["label"].value_counts(normalize=True).rename("label share"))


if __name__ == "__main__":
    main()
