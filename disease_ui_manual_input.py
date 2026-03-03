import pandas as pd
import tkinter as tk
from tkinter import messagebox
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ================= LOAD DATA =================
df = pd.read_csv("Training.csv")

X = df.drop("disease", axis=1)
y = df["disease"]

symptoms = X.columns.tolist()

# ================= TRAIN SUPERVISED MODELS =================
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X, y)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X, y)

# ================= PCA + KMEANS =================
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

kmeans = KMeans(n_clusters=5, random_state=42)
kmeans.fit(X_pca)

# ================= UI SETUP =================
window = tk.Tk()
window.title("Disease Prediction Using Machine Learning")
window.geometry("750x700")

tk.Label(window, text="Disease Prediction System",
         font=("Arial", 16, "bold")).pack(pady=10)

tk.Label(window,
         text="Enter 1 if symptom is present, else 0",
         font=("Arial", 11)).pack()

# ================= INPUT FIELDS =================
entries = {}
frame = tk.Frame(window)
frame.pack(pady=10)

for symptom in symptoms:
    row = tk.Frame(frame)
    row.pack(fill="x", pady=2)

    tk.Label(row, text=symptom, width=25, anchor="w").pack(side="left")
    entry = tk.Entry(row, width=5)
    entry.insert(0, "0")
    entry.pack(side="left")
    entries[symptom] = entry

def get_input():
    try:
        return [[int(entries[s].get()) for s in symptoms]]
    except ValueError:
        messagebox.showerror("Input Error", "Please enter only 0 or 1")
        return None

# ================= BUTTON FUNCTIONS =================

# ---- SUPERVISED ----
def decision_tree_output():
    data = get_input()
    if data:
        pred = dt_model.predict(data)[0]
        messagebox.showinfo(
            "Decision Tree Output",
            f"Supervised Learning (Decision Tree)\n\nPredicted Disease:\n{pred}"
        )

def random_forest_output():
    data = get_input()
    if data:
        pred = rf_model.predict(data)[0]
        messagebox.showinfo(
            "Random Forest Output",
            f"Supervised Learning (Random Forest)\n\nPredicted Disease:\n{pred}"
        )

# ---- UNSUPERVISED ----
def kmeans_text_output():
    data = get_input()
    if data:
        user_pca = pca.transform(data)
        cluster = kmeans.predict(user_pca)[0]
        messagebox.showinfo(
            "K-Means Output",
            f"Unsupervised Learning (K-Means)\n\nUser belongs to Cluster {cluster}"
        )

def kmeans_graph_output():
    data = get_input()
    if data:
        user_pca = pca.transform(data)

        plt.figure(figsize=(6,4))
        plt.scatter(
            X_pca[:,0], X_pca[:,1],
            c=kmeans.labels_, cmap="viridis", alpha=0.4
        )
        plt.scatter(
            user_pca[0][0], user_pca[0][1],
            color="red", s=150, marker="*",
            label="User Input"
        )
        plt.xlabel("Principal Component 1")
        plt.ylabel("Principal Component 2")
        plt.title("K-Means Clustering Visualization")
        plt.legend()
        plt.show()

def pca_text_output():
    data = get_input()
    if data:
        comp = pca.transform(data)
        messagebox.showinfo(
            "PCA Output",
            f"Unsupervised Learning (PCA)\n\n"
            f"Principal Component 1: {comp[0][0]:.2f}\n"
            f"Principal Component 2: {comp[0][1]:.2f}"
        )

def pca_graph_output():
    data = get_input()
    if data:
        user_pca = pca.transform(data)

        plt.figure(figsize=(6,4))
        plt.scatter(X_pca[:,0], X_pca[:,1], alpha=0.3, label="Dataset")
        plt.scatter(
            user_pca[0][0], user_pca[0][1],
            color="red", s=120, label="User Input"
        )
        plt.xlabel("Principal Component 1")
        plt.ylabel("Principal Component 2")
        plt.title("PCA Visualization")
        plt.legend()
        plt.show()

# ================= BUTTONS =================

tk.Label(window, text="Supervised Learning Models",
         font=("Arial", 12, "bold")).pack(pady=10)

tk.Button(window, text="Decision Tree Prediction",
          command=decision_tree_output,
          width=35, bg="lightblue").pack(pady=4)

tk.Button(window, text="Random Forest Prediction",
          command=random_forest_output,
          width=35, bg="lightgreen").pack(pady=4)

tk.Label(window, text="Unsupervised Learning Models",
         font=("Arial", 12, "bold")).pack(pady=10)

tk.Button(window, text="K-Means Cluster (Text Output)",
          command=kmeans_text_output,
          width=35, bg="orange").pack(pady=4)

tk.Button(window, text="K-Means Cluster (Graph)",
          command=kmeans_graph_output,
          width=35, bg="orange").pack(pady=4)

tk.Button(window, text="PCA Numeric Output",
          command=pca_text_output,
          width=35, bg="pink").pack(pady=4)

tk.Button(window, text="PCA Graph",
          command=pca_graph_output,
          width=35, bg="violet").pack(pady=4)

window.mainloop()