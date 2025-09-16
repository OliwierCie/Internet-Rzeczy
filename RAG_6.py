#Tutaj tworzymy system RAG, ładujemy dane z wcześniej, dajemy mozliwość chatu i zadawania pytań,
#rozpoznanie daty i odpowiedz z uwzglednieniem czy to przyszłość czy przeszłość bo chat miał problem
# model chatu to GPT-4o-mini
import os
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI
import re
from datetime import datetime, timedelta

# do pobrania: pip install pandas chromadb openai

#Konfigurujemy na podstawie ścieżek do wcześniejszych plików
HISTORY_PATH = "data/history/historia_jakosci_powietrza"
FORECAST_PATH = "data/processed/prognoza_prophet.csv"
WHO_LIMIT_PM25 = 15  
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # ustaw w systemie: setx OPENAI_API_KEY "tutaj trzeb mój klucz wkleić z wiadomośći email"

client = OpenAI(api_key=OPENAI_API_KEY)

# przygotowanie danych tekstowych - tutaj funkcja przygotowuje listę z histroii i prognoz, które
# będą wgrane do bazy RAG
def prepare_texts():
    texts = []
    ids = []

    if os.path.exists(HISTORY_PATH): #dane histryczne ale jesli są już
        df = pd.read_csv(HISTORY_PATH, parse_dates=["time"])
        df = df.sort_values("time")
        for row in df.itertuples():
            texts.append(f"{row.time.date()} - PM2.5={row.pm2_5}, PM10={row.pm10}")
            ids.append(f"hist-{row.Index}")

    if os.path.exists(FORECAST_PATH): #dane z ostatnich 7 dni
        forecast = pd.read_csv(FORECAST_PATH, parse_dates=["ds"])
        for row in forecast.tail(7).itertuples():
            warn = "⚠️ PRZEKROCZENIE NORMY!" if row.yhat > WHO_LIMIT_PM25 else "OK"
            texts.append(f"Prognoza na {row.ds.date()} - PM2.5={row.yhat:.2f} ({warn})")
            ids.append(f"fc-{row.Index}")

    return texts, ids


# Baza wektorowa - klient tam wrzuca nasze teksty
def build_vector_db(texts, ids):
    chroma_client = chromadb.Client()
    embed_fn = embedding_functions.DefaultEmbeddingFunction()  # prosty embedding z Chroma
    collection = chroma_client.get_or_create_collection(
        name="air_quality_rag", embedding_function=embed_fn
    )

    # reset przed ponownym wgraniem - czyszczenie
    if collection.count() > 0:
        collection.delete(ids=collection.get()["ids"])

    collection.add(documents=texts, ids=ids)
    print(f"✅ Dodano {len(texts)} dokumentów do bazy RAG")
    return collection


# Funkcja wyszukuje dane i wczytuje prognoze, ale sprawdza czy mówimy o przyszłości czy prześłości
# bo bez tego chat mówił np ze 17 września (za 2 dni) BYŁA jakaś pogoda, co było sprzeczne z logiką
#i wtedy budujemy juz prompt
def ask_question(query, collection):
    results = collection.query(query_texts=[query], n_results=5)
    df_forecast = pd.read_csv("data/processed/prognoza_prophet.csv", parse_dates=["ds"])
    filtered_df = detect_date_from_question(query, df_forecast)


    if filtered_df.empty:
        context = "Brak prognozy dla podanej daty."

    else:
        context = filtered_df.to_string(index=False)
    
        # Ustal, czy pytanie dotyczy przyszłości czy przeszłości
    today = datetime.now().date()
    if not filtered_df.empty:
        target_date = filtered_df['ds'].dt.date.iloc[0]
        tense = "PRZYSZŁOŚĆ" if target_date >= today else "PRZESZŁOŚĆ"
    else:
        tense = "NIEOKREŚLONE"

    prompt = f"""
    Jesteś ekspertem ds. jakości powietrza w Berlinie.
    Masz dostęp do danych historycznych i prognoz jakości powietrza.

    Bardzo ważne:
    - ZAWSZE licz dni ("jutro", "za 2 dni" itd.) względem dzisiejszej daty: {today.strftime("%d.%m.%Y")}.
    - Ignoruj jakikolwiek wcześniejszy kontekst lub datę z poprzednich pytań.

    Dane:
    {context}

    Instrukcja:
    - Jeśli dane dotyczą przyszłości (tense={tense}), pisz w czasie przyszłym ("będzie").
    - Jeśli dotyczą przeszłości, pisz w czasie przeszłym ("była").
    - Odpowiedź powinna być krótka i jasna, w języku polskim.
    - Podaj datę w czytelnej formie (np. 18 września 2025).
    - Dodaj prostą interpretację (np. dobra, umiarkowana, zła jakość powietrza).

    Pytanie: {query}
    """



#wysyłamy ten prompt
    if OPENAI_API_KEY:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": "Jesteś asystentem RAG."},
                      {"role": "user", "content": prompt}]
        )
        print("💬 Odpowiedź:\n", response.choices[0].message.content)
    else:
        print("Brak OPENAI_API_KEY – pokazuję tylko kontekst:\n", context)

def detect_date_from_question(question: str, df: pd.DataFrame):
    today = datetime.now().date()

  
    q = question.lower() # małe litery tez akceptuje, a niżej obsługiwane słowa co do daty

    if "dzis" in q:  
        target_date = today
    elif "jutro" in q:
        target_date = today + timedelta(days=1)
    elif "pojutrze" in q:
        target_date = today + timedelta(days=2)
    elif m := re.search(r"za (\d+) dni", q):
        days = int(m.group(1))
        target_date = today + timedelta(days=days)
    else:
        # jesli nie ma wzkazania daty to cala prognoza
        
            
        if m := re.search(r"(\d{1,2})[.\-/](\d{1,2})(?:[.\-/](\d{4}))?", q):
            day, month, year = int(m.group(1)), int(m.group(2)), m.group(3)
            year = int(year) if year else today.year
            try:
                target_date = datetime(year, month, day).date()
                return df[df["ds"].dt.date == target_date]
            except ValueError:
                pass  # jeśli damy złą date to ignoruje to i zwroci nam wszystko
        return df

    return df[df["ds"].dt.date == target_date]

# przechodzimy do glownej funkcji naszego programu, przygotowujemy dane, 
# budujemy baze wektorową i petla w ktorej pytamy o jakos powietrza az do wpisania exit
#albo az skoncza sie tokeny na chacie i bedzie trzeba odczekac kilka dni
if __name__ == "__main__":
    texts, ids = prepare_texts()
    if not texts:
        raise RuntimeError("Brak danych historycznych ani prognoz! Uruchom najpierw pipeline zbierania danych.")

    collection = build_vector_db(texts, ids)

    print("🔎 RAG gotowy! Zadawaj pytania (np. 'Czy w tym tygodniu są przekroczenia norm PM2.5?').")
    print("Napisz 'exit', aby wyjść.\n")

    while True:
        query = input("❓ Twoje pytanie: ")
        if query.lower() in ["exit", "quit"]:
            break
        ask_question(query, collection)
    