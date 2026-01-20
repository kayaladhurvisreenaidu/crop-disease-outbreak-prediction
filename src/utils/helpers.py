import pandas as pd

def add_interaction_features(df):
    df['temp_humidity'] = df['temperature'] * df['humidity']
    df['soil_wind'] = df['soil_moisture'] * df['wind_speed']
    return df