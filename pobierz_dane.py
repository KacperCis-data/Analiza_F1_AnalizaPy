"""
Pobieranie wszystkich historycznych danych z OpenF1 API (https://openf1.org).

Struktura wyników:
    data/raw/<rok>/<meeting_key>_<nazwa_GP>/<session_key>_<nazwa_sesji>/<endpoint>.csv
    data/raw/<rok>/meetings.csv
    data/raw/<rok>/sessions.csv

Skrypt można przerwać (Ctrl+C) i odpalić ponownie – pliki, które już istnieją,
są pomijane, więc pobieranie wznawia się od miejsca przerwania.

Przykłady:
    python pobierz_dane.py                          # wszystkie lata, bez telemetrii
    python pobierz_dane.py --years 2024             # tylko sezon 2024
    python pobierz_dane.py --years 2024 --telemetry # + car_data i location (DUŻO danych)
    python pobierz_dane.py --endpoints laps stints pit
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

BASE_URL = "https://api.openf1.org/v1"
FIRST_YEAR = 2023  # OpenF1 ma dane historyczne od sezonu 2023

# Endpointy pobierane raz na sesję (filtr: session_key)
SESSION_ENDPOINTS = [
    "drivers",
    "laps",
    "pit",
    "stints",
    "position",
    "intervals",
    "race_control",
    "weather",
    "team_radio",
    "session_result",
    "starting_grid",
    "overtakes",
    "championship_drivers",
    "championship_teams",
]

# Endpointy, które mają sens tylko dla wyścigów (Race / Sprint) – oszczędza zapytania
RACE_ONLY = {"intervals", "overtakes", "starting_grid", "championship_drivers", "championship_teams"}

# Telemetria (~3.7 Hz) – pobierana per kierowca, bo to ogromne ilości danych
TELEMETRY_ENDPOINTS = ["car_data", "location"]


class RateLimiter:
    """Pilnuje limitu darmowego planu: 3 zapytania/s i 30 zapytań/min."""

    def __init__(self, per_minute: int = 30):
        self.min_interval = 60.0 / per_minute + 0.05
        self.last = 0.0

    def wait(self) -> None:
        delta = time.monotonic() - self.last
        if delta < self.min_interval:
            time.sleep(self.min_interval - delta)
        self.last = time.monotonic()


class OpenF1Client:
    def __init__(self, per_minute: int = 30, timeout: int = 120):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "Analiza_F1_AnalizaPy (github.com/KacperCis-data)"
        self.limiter = RateLimiter(per_minute)
        self.timeout = timeout

    @staticmethod
    def _build_url(endpoint: str, filters: list[tuple[str, str, object]]) -> str:
        # OpenF1 używa operatorów w nazwie parametru (np. date>=...), więc składamy URL ręcznie
        query = "&".join(f"{key}{op}{quote(str(value), safe=':')}" for key, op, value in filters)
        return f"{BASE_URL}/{endpoint}" + (f"?{query}" if query else "")

    def get(self, endpoint: str, filters: list[tuple[str, str, object]] | None = None,
            max_retries: int = 6) -> list[dict]:
        url = self._build_url(endpoint, filters or [])
        for attempt in range(1, max_retries + 1):
            self.limiter.wait()
            try:
                r = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as e:
                wait = min(2 ** attempt, 60)
                print(f"    ! błąd sieci ({e.__class__.__name__}), ponawiam za {wait}s")
                time.sleep(wait)
                continue

            if r.status_code == 200:
                data = r.json()
                return data if isinstance(data, list) else []
            if r.status_code == 404:  # brak wyników dla filtra
                return []
            if r.status_code == 429:  # przekroczony limit
                wait = int(r.headers.get("Retry-After", 0)) or min(10 * attempt, 120)
                print(f"    ! limit zapytań (429), czekam {wait}s")
                time.sleep(wait)
                continue
            if r.status_code in (413, 422) or r.status_code >= 500:
                # Za dużo danych w jednym zapytaniu albo problem serwera
                if r.status_code in (413, 422) or attempt == max_retries:
                    raise TooMuchData(f"{r.status_code} dla {url}")
                wait = min(2 ** attempt, 60)
                print(f"    ! błąd serwera {r.status_code}, ponawiam za {wait}s")
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {r.status_code} dla {url}: {r.text[:200]}")
        raise RuntimeError(f"Nie udało się pobrać {url} po {max_retries} próbach")


class TooMuchData(Exception):
    pass


# ----------------------------------------------------------------------------- pomocnicze

def slug(text: str) -> str:
    text = re.sub(r"[^\w\s-]", "", str(text), flags=re.UNICODE).strip()
    return re.sub(r"[\s-]+", "_", text)


def parse_dt(value: str) -> datetime:
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def save(records: list[dict], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    # Pusty plik też zapisujemy – dzięki temu przy wznowieniu nie pytamy API drugi raz
    pd.DataFrame(records).to_csv(tmp, index=False)
    tmp.replace(path)
    return len(records)


def is_race(session: dict) -> bool:
    return str(session.get("session_type", "")).lower() == "race"


def is_finished(session: dict) -> bool:
    """Dane live (do 30 min po sesji) są płatne – pomijamy trwające/przyszłe sesje."""
    end = session.get("date_end")
    if not end:
        return False
    return parse_dt(end) < datetime.now(timezone.utc) - timedelta(minutes=45)


# ----------------------------------------------------------------------------- pobieranie

def fetch_telemetry(client: OpenF1Client, endpoint: str, session: dict, driver: int) -> list[dict]:
    """Telemetria jednego kierowcy; jeśli całość jest za duża, dzieli sesję na okna czasowe."""
    base = [("session_key", "=", session["session_key"]), ("driver_number", "=", driver)]
    try:
        return client.get(endpoint, base)
    except TooMuchData:
        pass

    start, end = parse_dt(session["date_start"]), parse_dt(session["date_end"])
    window = timedelta(minutes=15)
    records: list[dict] = []
    t = start - timedelta(minutes=30)  # zapas, bo auta wyjeżdżają przed oficjalnym startem
    while t < end + timedelta(minutes=30):
        filters = base + [("date", ">=", t.isoformat()), ("date", "<", (t + window).isoformat())]
        records.extend(client.get(endpoint, filters))
        t += window
    return records


def download_session(client: OpenF1Client, session: dict, folder: Path,
                     endpoints: list[str], telemetry: bool) -> None:
    for ep in endpoints:
        if ep in RACE_ONLY and not is_race(session):
            continue
        path = folder / f"{ep}.csv"
        if path.exists():
            continue
        try:
            n = save(client.get(ep, [("session_key", "=", session["session_key"])]), path)
            print(f"    {ep:<22} {n:>7} wierszy")
        except TooMuchData as e:
            print(f"    ! {ep}: za dużo danych naraz, pomijam ({e})")

    if not telemetry:
        return

    drivers_file = folder / "drivers.csv"
    if drivers_file.exists() and drivers_file.stat().st_size > 1:
        try:
            drivers = pd.read_csv(drivers_file)["driver_number"].dropna().astype(int).unique()
        except (pd.errors.EmptyDataError, KeyError):
            drivers = []
    else:
        drivers = [d["driver_number"] for d in
                   client.get("drivers", [("session_key", "=", session["session_key"])])]

    for ep in TELEMETRY_ENDPOINTS:
        for drv in sorted(set(int(d) for d in drivers)):
            path = folder / ep / f"driver_{drv}.csv"
            if path.exists():
                continue
            n = save(fetch_telemetry(client, ep, session, drv), path)
            print(f"    {ep}/driver_{drv:<10} {n:>7} wierszy")


def main() -> None:
    current_year = datetime.now(timezone.utc).year
    parser = argparse.ArgumentParser(description="Pobiera dane historyczne z OpenF1 API.")
    parser.add_argument("--years", nargs="+", type=int,
                        default=list(range(FIRST_YEAR, current_year + 1)),
                        help="Sezony do pobrania (domyślnie wszystkie od 2023).")
    parser.add_argument("--endpoints", nargs="+", default=SESSION_ENDPOINTS,
                        choices=SESSION_ENDPOINTS, help="Które endpointy pobrać.")
    parser.add_argument("--telemetry", action="store_true",
                        help="Pobierz też car_data i location (bardzo dużo danych i czasu).")
    parser.add_argument("--out", type=Path, default=Path("data/raw"), help="Folder docelowy.")
    parser.add_argument("--per-minute", type=int, default=30,
                        help="Limit zapytań na minutę (darmowy plan: 30, sponsor: 60).")
    args = parser.parse_args()

    client = OpenF1Client(per_minute=args.per_minute)

    for year in args.years:
        print(f"\n===== Sezon {year} =====")
        year_dir = args.out / str(year)
        meetings = client.get("meetings", [("year", "=", year)])
        save(meetings, year_dir / "meetings.csv")
        sessions_all = client.get("sessions", [("year", "=", year)])
        save(sessions_all, year_dir / "sessions.csv")

        for meeting in sorted(meetings, key=lambda m: m.get("date_start", "")):
            m_dir = year_dir / f"{meeting['meeting_key']}_{slug(meeting.get('meeting_name', ''))}"
            sessions = [s for s in sessions_all if s.get("meeting_key") == meeting["meeting_key"]]
            print(f"\n{meeting.get('meeting_name')} ({len(sessions)} sesji)")

            for s in sorted(sessions, key=lambda s: s.get("date_start", "")):
                if not is_finished(s):
                    print(f"  - {s.get('session_name')}: jeszcze się nie odbyła / trwa, pomijam")
                    continue
                s_dir = m_dir / f"{s['session_key']}_{slug(s.get('session_name', ''))}"
                print(f"  - {s.get('session_name')} (session_key={s['session_key']})")
                download_session(client, s, s_dir, args.endpoints, args.telemetry)

    print("\nGotowe.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPrzerwano – odpal ponownie, żeby wznowić od tego miejsca.")
        sys.exit(1)
