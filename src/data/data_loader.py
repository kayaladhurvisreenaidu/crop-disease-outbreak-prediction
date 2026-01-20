import pandas as pd

def load_weather(path="data/raw/weather_data.csv"):
    return pd.read_csv(path)

def load_soil(path="data/raw/soil_data_incl_rain_v3.csv"):
    return pd.read_csv(path)

def load_crop(path="data/raw/ICRISAT_District_Level_Data.csv"):
    return pd.read_csv(path)

print("loaded successfully")