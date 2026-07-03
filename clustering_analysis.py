"""
=========================================================================
TUGAS: DATA CLEANING + UNSUPERVISED LEARNING (CLUSTERING)
Dataset : Titanic Passenger Dataset (publik, mirror GitHub datasciencedojo)
Sumber  : https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv
Algoritma: K-Means Clustering
=========================================================================

Cara jalanin:
    python3 clustering_analysis.py

Output yang dihasilkan (folder 'output/'):
    - titanic_cleaned.csv          -> dataset setelah cleaning
    - titanic_clustered.csv        -> dataset final + label cluster
    - 01_missing_values.png        -> visualisasi missing value sebelum cleaning
    - 02_elbow_silhouette.png      -> evaluasi jumlah cluster optimal
    - 03_clusters_pca.png          -> visualisasi cluster (PCA 2D)
    - 04_cluster_profile.png       -> karakteristik tiap cluster
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

RAW_PATH = "titanic_raw.csv"
OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42

# =========================================================================
# 1. LOAD DATA MENTAH
# =========================================================================
print("=" * 70)
print("1. MEMUAT DATA MENTAH")
print("=" * 70)

df = pd.read_csv(RAW_PATH)
print(f"Ukuran data awal : {df.shape[0]} baris, {df.shape[1]} kolom")
print("\nInfo tipe data:")
print(df.dtypes)

# Visualisasi missing value SEBELUM cleaning
missing_before = df.isnull().sum()
missing_before = missing_before[missing_before > 0].sort_values(ascending=False)
print("\nJumlah missing value per kolom (sebelum cleaning):")
print(missing_before)

plt.figure(figsize=(7, 4))
sns.barplot(x=missing_before.values, y=missing_before.index, color="#e07a5f")
plt.title("Jumlah Missing Value per Kolom (Sebelum Cleaning)")
plt.xlabel("Jumlah baris kosong")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/01_missing_values.png")
plt.close()

# Cek duplikat baris persis (exact duplicate)
n_dupes = df.duplicated().sum()
print(f"\nJumlah baris duplikat persis (semua kolom sama): {n_dupes}")

# Cek duplikat berdasarkan Ticket + Name (indikasi entri ganda)
n_dupes_key = df.duplicated(subset=["Name", "Ticket"]).sum()
print(f"Jumlah duplikat berdasarkan (Name, Ticket): {n_dupes_key}")

# =========================================================================
# 2. DATA CLEANING
# =========================================================================
print("\n" + "=" * 70)
print("2. DATA CLEANING")
print("=" * 70)

df_clean = df.copy()

# 2a. Hapus duplikat (jika ada) berdasarkan seluruh kolom & berdasarkan key unik
before = len(df_clean)
df_clean = df_clean.drop_duplicates()
df_clean = df_clean.drop_duplicates(subset=["Name", "Ticket"])
print(f"Baris terhapus karena duplikat: {before - len(df_clean)}")

# 2b. Tangani missing values
# - Age: imputasi pakai median per kelompok Title (lebih akurat daripada median global)
df_clean["Title"] = df_clean["Name"].str.extract(r",\s*([^\.]+)\.")
title_map = {
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
    "Lady": "Rare", "Countess": "Rare", "Capt": "Rare", "Col": "Rare",
    "Don": "Rare", "Dr": "Rare", "Major": "Rare", "Rev": "Rare",
    "Sir": "Rare", "Jonkheer": "Rare", "Dona": "Rare",
}
df_clean["Title"] = df_clean["Title"].replace(title_map)
df_clean["Title"] = df_clean["Title"].where(
    df_clean["Title"].isin(["Mr", "Mrs", "Miss", "Master", "Rare"]), "Rare"
)

age_median_by_title = df_clean.groupby("Title")["Age"].transform("median")
n_age_missing = df_clean["Age"].isnull().sum()
df_clean["Age"] = df_clean["Age"].fillna(age_median_by_title)
print(f"Age: {n_age_missing} nilai kosong diimputasi dengan median per Title")

# - Embarked: imputasi pakai modus (nilai paling sering)
n_emb_missing = df_clean["Embarked"].isnull().sum()
df_clean["Embarked"] = df_clean["Embarked"].fillna(df_clean["Embarked"].mode()[0])
print(f"Embarked: {n_emb_missing} nilai kosong diimputasi dengan modus "
      f"('{df_clean['Embarked'].mode()[0]}')")

# - Cabin: >75% kosong -> tidak layak diimputasi. Diubah jadi fitur biner
#   'HasCabin' (1 = data kabin tercatat, 0 = tidak), lalu kolom asli dibuang.
df_clean["HasCabin"] = df_clean["Cabin"].notnull().astype(int)
df_clean = df_clean.drop(columns=["Cabin"])
print("Cabin: diubah jadi fitur biner 'HasCabin' (kolom asli terlalu banyak "
      "kosong untuk diimputasi wajar)")

# 2c. Feature engineering tambahan yang relevan untuk clustering
df_clean["FamilySize"] = df_clean["SibSp"] + df_clean["Parch"] + 1
df_clean["IsAlone"] = (df_clean["FamilySize"] == 1).astype(int)

# 2d. Encoding data kategorikal
le_sex = LabelEncoder()
df_clean["Sex_enc"] = le_sex.fit_transform(df_clean["Sex"])  # male=1, female=0 (cek urutan)

embarked_dummies = pd.get_dummies(df_clean["Embarked"], prefix="Embarked", drop_first=True)
df_clean = pd.concat([df_clean, embarked_dummies], axis=1)

print("\nCek akhir missing value setelah cleaning:")
print(df_clean.isnull().sum().sum(), "total nilai kosong tersisa")

# Simpan dataset hasil cleaning
cols_keep = [
    "PassengerId", "Survived", "Pclass", "Name", "Title", "Sex", "Sex_enc",
    "Age", "SibSp", "Parch", "FamilySize", "IsAlone", "Fare",
    "Embarked", *embarked_dummies.columns, "HasCabin"
]
df_clean_export = df_clean[cols_keep]
df_clean_export.to_csv(f"{OUT_DIR}/titanic_cleaned.csv", index=False)
print(f"\nDataset bersih disimpan -> {OUT_DIR}/titanic_cleaned.csv "
      f"({df_clean_export.shape[0]} baris, {df_clean_export.shape[1]} kolom)")

# =========================================================================
# 3. PERSIAPAN FITUR UNTUK CLUSTERING
# =========================================================================
print("\n" + "=" * 70)
print("3. PERSIAPAN FITUR & SCALING")
print("=" * 70)

feature_cols = [
    "Pclass", "Sex_enc", "Age", "FamilySize", "Fare", "HasCabin",
    *embarked_dummies.columns
]
X = df_clean[feature_cols].astype(float)
print("Fitur yang dipakai untuk clustering:", feature_cols)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Standarisasi (z-score) selesai -> mean=0, std=1 untuk tiap fitur numerik")

# =========================================================================
# 4. MENENTUKAN JUMLAH CLUSTER OPTIMAL (ELBOW + SILHOUETTE)
# =========================================================================
print("\n" + "=" * 70)
print("4. EVALUASI JUMLAH CLUSTER (ELBOW METHOD + SILHOUETTE SCORE)")
print("=" * 70)

k_range = range(2, 11)
inertias = []
sil_scores = []

for k in k_range:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil = silhouette_score(X_scaled, labels)
    sil_scores.append(sil)
    print(f"k={k:2d} | inertia={km.inertia_:9.1f} | silhouette={sil:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(list(k_range), inertias, marker="o", color="#3d5a80")
axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Jumlah Cluster (k)")
axes[0].set_ylabel("Inertia (WCSS)")

axes[1].plot(list(k_range), sil_scores, marker="o", color="#e07a5f")
axes[1].set_title("Silhouette Score per k")
axes[1].set_xlabel("Jumlah Cluster (k)")
axes[1].set_ylabel("Silhouette Score")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/02_elbow_silhouette.png")
plt.close()

best_k = list(k_range)[int(np.argmax(sil_scores))]
print(f"\n>> k dengan silhouette score tertinggi: k={best_k} "
      f"(silhouette={max(sil_scores):.4f})")

# =========================================================================
# 5. TRAINING FINAL K-MEANS
# =========================================================================
print("\n" + "=" * 70)
print(f"5. TRAINING K-MEANS FINAL (k={best_k})")
print("=" * 70)

kmeans_final = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
cluster_labels = kmeans_final.fit_predict(X_scaled)
df_clean["Cluster"] = cluster_labels

final_silhouette = silhouette_score(X_scaled, cluster_labels)
print(f"Silhouette score final: {final_silhouette:.4f}")
print("\nJumlah anggota tiap cluster:")
print(df_clean["Cluster"].value_counts().sort_index())

# =========================================================================
# 6. VISUALISASI CLUSTER (PCA 2D)
# =========================================================================
print("\n" + "=" * 70)
print("6. VISUALISASI HASIL CLUSTERING (PCA 2D)")
print("=" * 70)

pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_scaled)
print(f"Variansi terjelaskan oleh 2 komponen PCA: "
      f"{pca.explained_variance_ratio_.sum()*100:.1f}%")

plt.figure(figsize=(7, 6))
palette = sns.color_palette("Set2", best_k)
for c in range(best_k):
    mask = cluster_labels == c
    plt.scatter(X_pca[mask, 0], X_pca[mask, 1],
                s=25, alpha=0.7, color=palette[c], label=f"Cluster {c}")
centers_pca = pca.transform(kmeans_final.cluster_centers_)
plt.scatter(centers_pca[:, 0], centers_pca[:, 1],
            s=250, c="black", marker="X", label="Centroid")
plt.title(f"Hasil K-Means Clustering (k={best_k}) — Proyeksi PCA 2D")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/03_clusters_pca.png")
plt.close()

# =========================================================================
# 7. PROFIL / KARAKTERISTIK TIAP CLUSTER
# =========================================================================
print("\n" + "=" * 70)
print("7. KARAKTERISTIK TIAP CLUSTER")
print("=" * 70)

profile_cols = ["Pclass", "Age", "FamilySize", "Fare", "HasCabin", "Survived"]
cluster_profile = df_clean.groupby("Cluster")[profile_cols].mean().round(2)
cluster_profile["Sex_dominant"] = df_clean.groupby("Cluster")["Sex"].agg(
    lambda x: x.value_counts().idxmax()
)
cluster_profile["Jumlah_penumpang"] = df_clean["Cluster"].value_counts().sort_index()
print(cluster_profile)

cluster_profile.to_csv(f"{OUT_DIR}/cluster_profile_summary.csv")

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
plot_cols = ["Pclass", "Age", "FamilySize", "Fare", "HasCabin", "Survived"]
for ax, col in zip(axes.flat, plot_cols):
    sns.barplot(x=cluster_profile.index, y=cluster_profile[col], ax=ax,
                palette="Set2")
    ax.set_title(f"Rata-rata {col} per Cluster")
    ax.set_xlabel("Cluster")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/04_cluster_profile.png")
plt.close()

# =========================================================================
# 8. SIMPAN DATASET FINAL (DENGAN LABEL CLUSTER)
# =========================================================================
final_export_cols = cols_keep + ["Cluster"]
df_clean[final_export_cols].to_csv(f"{OUT_DIR}/titanic_clustered.csv", index=False)
print(f"\nDataset final (dengan label cluster) disimpan -> "
      f"{OUT_DIR}/titanic_clustered.csv")

print("\n" + "=" * 70)
print("SELESAI. Semua output ada di folder 'output/'.")
print("=" * 70)
