#tworzymy historie i łączymy stare dany z tymi nowymi i je oczyszczam czyli usuwamy duplikaty i sortujemy

import pandas as pd
import os

# do pobrania: pip install pandas


def append_to_history(new_data, path="data/history/historia_jakosci_powietrza.csv"):
    os.makedirs("data/history", exist_ok=True)

    if os.path.exists(path):
        old = pd.read_csv(path, parse_dates=["time"])
        combined = pd.concat([old, new_data]).drop_duplicates(subset=["time"]).sort_values("time")
    else:
        combined = new_data

    combined.to_csv(path, index=False)
    print(f"✅ Zaktualizowano historię ({len(combined)} rekordów)")
    return combined
