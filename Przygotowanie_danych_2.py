# Tu wczytujemy plik CSV z którego porządkujemy dane 

import pandas as pd
import os

# do pobrania: pip install pandas

# trzeba zrobić folder gdzie będa nasze dane i go wczytujemy
def preprocess_data(input_path="data/surowe/surowe_dane.csv", output_path="data/processed/prognoza_prophet.csv"):
    os.makedirs("data/processed", exist_ok=True)
    df = pd.read_csv(input_path, parse_dates=["time"])

    # porzadkujemy/sortujemy nasze wyniki(godziny) i usuwamy powielone
    df = df.drop_duplicates(subset=["time"]).sort_values("time")

    # interpolacja - czyli uzupemnienie brakow
    df["pm10"] = df["pm10"].interpolate()
    df["pm2_5"] = df["pm2_5"].interpolate()

    # Zamieniamy to na dzienne dane 
    daily = df.resample("D", on="time").mean(numeric_only=True).reset_index()

    #zapisujemy to do CSV
    daily.to_csv(output_path, index=False)
    print(f"✅ Dane przetworzone i zapisane do {output_path}")
    return daily

if __name__ == "__main__":
    preprocess_data()
