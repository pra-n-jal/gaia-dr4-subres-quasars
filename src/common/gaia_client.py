"""
Resilient ESA Gaia DR4 TAP/ADQL & DataLink Client with Local Parquet/CSV Caching.
Handles transient 503 overload responses and caches every query deterministically.
"""

import os
import time
import hashlib
import io
import requests
import pandas as pd
from pathlib import Path

TAP_SYNC_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
DATALINK_URL = "https://gea.esac.esa.int/data-server/data"

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def query_gaia_adql(
    adql: str,
    cache_name: str | None = None,
    max_retries: int = 8,
    timeout: int = 60,
) -> pd.DataFrame:
    """
    Execute an ADQL query against ESA Gaia DR4 TAP sync endpoint with exponential backoff
    and local CSV/Parquet caching.
    """
    if cache_name is None:
        h = hashlib.sha256(adql.encode("utf-8")).hexdigest()[:16]
        cache_name = f"tap_{h}"

    cache_path = CACHE_DIR / f"{cache_name}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    last_err = None
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                TAP_SYNC_URL,
                data={
                    "REQUEST": "doQuery",
                    "LANG": "ADQL",
                    "FORMAT": "csv",
                    "QUERY": adql,
                },
                timeout=timeout,
            )
            if resp.status_code == 200 and not resp.text.lstrip().startswith("<"):
                df = pd.read_csv(io.StringIO(resp.text))
                df.to_parquet(cache_path, index=False)
                return df
            if resp.status_code == 400:
                raise RuntimeError(f"Gaia TAP ADQL 400 Error (non-retryable): {resp.text[:500]}")
            last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
        except Exception as exc:
            last_err = str(exc)

        wait = min(2.0 * (1.6 ** attempt), 30.0)
        time.sleep(wait)

    raise RuntimeError(f"Gaia TAP query failed after {max_retries} retries: {last_err}")


def fetch_datalink_epoch(
    source_id: int,
    retrieval_type: str = "EPOCH_ASTROMETRY",
    max_retries: int = 2,
    timeout: int = 60,
) -> pd.DataFrame | None:
    """
    Fetch individual Gaia DR4 DataLink product (EPOCH_ASTROMETRY or EPOCH_PHOTOMETRY)
    for a single source_id, with local caching. Returns None if unavailable/timed out.
    """
    cache_path = CACHE_DIR / f"dl_{retrieval_type}_{source_id}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    params = {
        "ID": f"Gaia DR4 {source_id}",
        "RETRIEVAL_TYPE": retrieval_type,
        "DATA_STRUCTURE": "DATAMODEL_STANDARD",
        "FORMAT": "csv",
    }
    for attempt in range(max_retries):
        try:
            resp = requests.get(DATALINK_URL, params=params, timeout=timeout)
            if resp.status_code == 200 and len(resp.text.strip()) > 0 and not resp.text.lstrip().startswith("<"):
                df = pd.read_csv(io.StringIO(resp.text))
                df.to_parquet(cache_path, index=False)
                return df
            if resp.status_code == 404:
                return None
        except Exception:
            pass
        time.sleep(2.0 * (attempt + 1))
    return None


def fetch_datalink_batch(
    source_ids: list[int],
    retrieval_type: str = "EPOCH_ASTROMETRY",
    max_workers: int = 4,
) -> dict[int, pd.DataFrame]:
    """Fetch DataLink products concurrently for a list of source_ids."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    out: dict[int, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(fetch_datalink_epoch, int(sid), retrieval_type): int(sid) for sid in source_ids}
        for fut in as_completed(futs):
            sid = futs[fut]
            try:
                res = fut.result()
                if res is not None and len(res) > 0:
                    out[sid] = res
            except Exception:
                pass
    return out
