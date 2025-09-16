#W tym pliku sprawdzamy czy przekroczono norme WHO czyli sprawdza czy PM2,5 jest większe niż 
#15 mikronów i jesli jest to daje o tym komunikat czyli alert (PM to ilość cząstek w powietrzu, 
#a dokładniej to pył zawieszony w powietrzu, PM=Particul;ate Matter)


import pandas as pd

# do pobrania: pip install pandas

#sprawdzamy wartość PM
def check_alerts(input_path="data/processed/prognoza_prophet.csv"):
    df = pd.read_csv(input_path, parse_dates=["ds"])
    alerts = df[df["yhat"] > 15]  # WHO limit
    if not alerts.empty:
        print("⚠️ ALERT: Prognozowane przekroczenia PM2.5")
        print(alerts[["ds", "yhat"]])
    else:
        print("✅ Brak prognozowanych przekroczeń")

if __name__ == "__main__":
    check_alerts()
