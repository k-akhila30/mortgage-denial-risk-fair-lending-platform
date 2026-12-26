"""Download Massachusetts HMDA originated+denied records, 2024 and 2025,
from the CFPB/FFIEC Data Browser API (public, no key). Raw files are not
committed to git; this script is the refresh path."""
import requests
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for year in (2024,2025):
    r=requests.get("https://ffiec.cfpb.gov/v2/data-browser-api/view/csv",
                   params={"states":"MA","years":year,"actions_taken":"1,3"},timeout=300)
    r.raise_for_status()
    out=ROOT/f"data/raw/hmda_ma_{year}.csv"; out.parent.mkdir(parents=True,exist_ok=True)
    out.write_bytes(r.content); print(year,len(r.content),"bytes ->",out)
