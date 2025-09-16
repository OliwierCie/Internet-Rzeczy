#Łączenie sie z API by zapisac dane do CSV

import openmeteo_requests 
import pandas as pd
import requests_cache
from retry_requests import retry
import os

# do pobrania: pip install openmeteo-requests pandas requests-cache retry-requests

def pobieranie_danych_berlin():
    cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)
    #   Tutaj mamy tworzenie klienta API z pamięcią podręczną i mechanizmem poprawiania

    # URL - tutaj ustawiamy parametry miasta berlin
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude": 52.52,
        "longitude": 13.41,
        "hourly": ["pm10", "pm2_5"],
        "timezone": "Europe/Berlin"
    }

    # Pobranie danych z wczesniejszej funkcji API
    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]  # tylko jedna lokalizacja

    print(f"\nCoordinates: {response.Latitude()}°N {response.Longitude()}°E")
    print(f"Elevation: {response.Elevation()} m asl")
    print(f"Timezone: {response.Timezone()} {response.TimezoneAbbreviation()}")

    # Tworzenie DataFrame - tabele z godzinowymi wartościami dla pogody w berlinie
    hourly = response.Hourly()
    hourly_pm10 = hourly.Variables(0).ValuesAsNumpy()
    hourly_pm2_5 = hourly.Variables(1).ValuesAsNumpy()

    hourly_data = {
        "time": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left"
        ),
        "pm10": hourly_pm10,
        "pm2_5": hourly_pm2_5
    }

    df = pd.DataFrame(hourly_data)
    print(df.head())

    # zapisuje tabelę do pliku csv
    os.makedirs("data/surowe", exist_ok=True)
    df.to_csv("data/surowe/surowe_dane.csv", index=False)
    print("✅ Dane zapisane do data/surowe/surowe_dane.csv")
    return df  
pobieranie_danych_berlin()