

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("train.csv")  

with open("task1_output.txt", "w") as f:
    
    f.write("Shape of dataset: " + str(df.shape) + "\n\n")
    f.write("First 5 rows:\n" + str(df.head()) + "\n\n")
    f.write("Summary Statistics:\n" + str(df.describe()) + "\n\n")
    f.write("Missing Values:\n" + str(df.isnull().sum()) + "\n\n")

    
    filtered = df[df["Age"] > 30]
    f.write("Passengers older than 30:\n" + str(filtered.head()) + "\n\n")

    
    grouped = df.groupby("Sex")["Age"].mean()
    f.write("Average Age by Sex:\n" + str(grouped) + "\n\n")

    survival_rate = df.groupby("Pclass")["Survived"].mean()
    f.write("Survival Rate by Passenger Class:\n" + str(survival_rate) + "\n\n")


df.to_csv("processed_train.csv", index=False)


plt.figure(figsize=(6,4))
plt.hist(df["Age"].dropna(), bins=20, edgecolor="black")
plt.xlabel("Age")
plt.ylabel("Count")
plt.title("Age Distribution")
plt.savefig("age_distribution.png")
plt.close()

plt.figure(figsize=(6,4))
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Survival Count by Sex")
plt.savefig("survival_by_sex.png")
plt.close()

plt.figure(figsize=(6,4))
sns.barplot(x="Pclass", y="Survived", data=df, ci=None)
plt.title("Survival Rate by Passenger Class")
plt.savefig("survival_by_class.png")
plt.close()

print(" All outputs saved:\n- task1_output.txt\n- processed_train.csv\n- age_distribution.png\n- survival_by_sex.png\n- survival_by_class.png")
