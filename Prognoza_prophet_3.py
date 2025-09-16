#W tym pliku Pobieramy dane z Api, dajemy je do histroii i przygotowujemy je do formatu
#by Prophet je odczytał, zapisujemy do CSV i tworzymy wykres

import requests
import pandas as pd
import os
from prophet import Prophet
import matplotlib.pyplot as plt
from Pobieranie_danych_berlin_1 import pobieranie_danych_berlin
from laczenie_csv_5 import append_to_history

# do pobrania: pip install pandas prophet matplotlib

API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
LAT, LON = 52.5200, 13.4050
TARGET_TZ = "Europe/Berlin"  # tutaj odpowiednia strefa czasowa jaka chcemy dostac 

#DataFrame dla Prophet
def prepare_prophet_df(df, value_col='pm2_5', target_tz=TARGET_TZ):
    df2 = df[['time', value_col]].rename(columns={'time': 'ds', value_col: 'y'}).copy()
    df2 = df2.dropna(subset=['y']).reset_index(drop=True)
    df2['ds'] = pd.to_datetime(df2['ds'])

    # Jeśli daty nie mają strefy czzasowej to dajemy UTC i zamieniamy dla Berlina
    try:
        if df2['ds'].dt.tz is None:
            df2['ds'] = df2['ds'].dt.tz_localize('UTC').dt.tz_convert(target_tz).dt.tz_localize(None)
            print("Założono UTC dla tz-naive i skonwertowano do", target_tz)
        else:
            # tutaj jesli daty maja strefe czasowa to zamieniamy na berlin i usuwany TZ
            df2['ds'] = df2['ds'].dt.tz_convert(target_tz).dt.tz_localize(None)
            print("Konwertowano tz-aware do", target_tz, "i usunięto timezone info.")
    except Exception as e:
        print("Uwaga: konwersja timezone napotkała problem:", e)
        df2['ds'] = pd.to_datetime(df2['ds']).dt.tz_localize(None)

    df2 = df2.sort_values('ds').reset_index(drop=True)
    return df2

def run_prophet(df_prophet, periods=7, freq='D', output_csv="data/processed/prognoza_prophet.csv"):
    if df_prophet.shape[0] < 48:
        print("Uwaga: masz mało punktów (mniej niż 48). Prognoza może być słaba.")
    model = Prophet(daily_seasonality=True, weekly_seasonality=True)
    model.fit(df_prophet)
    future = model.make_future_dataframe(periods=periods, freq=freq)
    forecast = model.predict(future)

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    forecast.to_csv(output_csv, index=False)
    print(f"✅ Prognoza zapisana do {output_csv}")

    # wykres 
    fig = model.plot(forecast)
    plt.title("Prophet forecast - pm2_5 (Berlin)")
    plt.xlabel("Data")
    plt.ylabel("pm2_5")
    plt.tight_layout()
    plt.savefig("data/processed/prognoza_prophet.png")
    print("✅ Wykres zapisany do data/processed/prognoza_prophet.png")
    return forecast

if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    df = pobieranie_danych_berlin()
    append_to_history(df)

    df_prophet = prepare_prophet_df(df, 'pm2_5')
    forecast = run_prophet(df_prophet, periods=7, freq='D')
