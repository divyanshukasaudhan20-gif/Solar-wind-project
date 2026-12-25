
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
##load csv file

df = pd.read_csv("data/solar_wind_clean.csv")

print(df.head())
print(df.shape)
print(df.info())
# Convert datetime column
df['datetime'] = pd.to_datetime(df['datetime'])

print(df.info())
# Solar Wind Velocity vs Time

plt.figure(figsize=(15, 5))

plt.plot(df['datetime'], df['Vsw'])

plt.xlabel("Time (UTC)")
plt.ylabel("Solar Wind Velocity (km/s)")
plt.title("Solar Wind Velocity vs Time")

plt.grid(True)
plt.tight_layout()

plt.show()