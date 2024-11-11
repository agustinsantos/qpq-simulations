import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv")
passangersList = df ['Passengers'].head(500).tolist()
monthList = df ['Month'].head(500).tolist()
plt.plot(monthList, passangersList, label = 'Month-passangers')
plt.xlabel('mes')
plt.ylabel('Pasajeros')
#plt.xticks(monthList)
plt.title('Número de pasajeros por mes')
plt.show()