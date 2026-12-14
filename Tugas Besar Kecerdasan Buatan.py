# ==============================================================================
# SISTEM PEMETAAN PREFERENSI MUSIK PENGGUNA MENGGUNAKAN GAUSSIAN NAIVE BAYES
# Dataset: Spotify Tracks Dataset (Kaggle - maharshipandya)
# ==============================================================================

# 1. INSTALL & IMPORT LIBRARY
!pip install -q kagglehub

import os
import math
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ------------------------------------------------------------------------------
# 2. LOAD DATASET DARI KAGGLE
# ------------------------------------------------------------------------------
print("Mengunduh dataset dari Kaggle...")
path = kagglehub.dataset_download("maharshipandya/-spotify-tracks-dataset")
csv_file = os.path.join(path, "dataset.csv")

df = pd.read_csv(csv_file)
print(f"Dataset berhasil dimuat! Total baris awal: {len(df):,}")

# ------------------------------------------------------------------------------
# 3. PREPROCESSING & PEMILIHAN FITUR PREFERENSI MUSIK
# ------------------------------------------------------------------------------
# Memilih 5 genre utama untuk pemetaan preferensi musik pengguna
target_genres = ['acoustic', 'classical', 'edm', 'hip-hop', 'rock']

# Filter dataset sesuai genre target dan hapus baris kosong / duplikat track_id
df_filtered = df[df['track_genre'].isin(target_genres)].copy()
df_filtered = df_filtered.drop_duplicates(subset=['track_id']).dropna()

# Fitur audio yang merepresentasikan karakteristik musik
features = [
    'danceability', 'energy', 'loudness', 'speechiness',
    'acousticness', 'instrumentalness', 'valence', 'tempo'
]

X = df_filtered[features]
y = df_filtered['track_genre']

print("\nDistribusi Data per Kategori Preferensi Musik:")
print(y.value_counts())

# Split data: 80% Training, 20% Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ------------------------------------------------------------------------------
# 4. PELATIHAN MODEL MACHINE LEARNING (GAUSSIAN NAIVE BAYES)
# ------------------------------------------------------------------------------
model = GaussianNB()
model.fit(X_train, y_train)

# Prediksi seluruh data testing
y_pred = model.predict(X_test)

# ------------------------------------------------------------------------------
# 5. PROSES PERHITUNGAN MANUAL NAIVE BAYES (STEP-BY-STEP SAAT DIJALANKAN)
# ------------------------------------------------------------------------------
print("\n" + "="*80)
print("RINCIAN PERHITUNGAN GAUSSIAN NAIVE BAYES (1 SAMPEL DATA UJI)")
print("="*80)

# Ambil 1 contoh lagu dari data testing
sample_idx = X_test.index[0]
sample_song = df_filtered.loc[sample_idx]
sample_x = X_test.iloc[0].values
actual_label = y_test.iloc[0]

print(f"Judul Lagu   : {sample_song['track_name']}")
print(f"Artis        : {sample_song['artists']}")
print(f"Label Asli   : {actual_label.upper()}")
print("\nNilai Fitur Audio Lagu Sampel (X):")
for f_name, f_val in zip(features, sample_x):
    print(f"  - {f_name:<18}: {f_val:.4f}")

print("\nRumus Gaussian Naive Bayes:")
print("  1. Prior      : P(C) = Jumlah Data Kelas C / Total Data Latih")
print("  2. Likelihood : P(x_i | C) = (1 / sqrt(2 * pi * var)) * exp(-((x_i - mean)^2) / (2 * var))")
print("  3. Posterior  : ln P(C | X) = ln P(C) + Σ ln P(x_i | C)")

classes = model.classes_
priors = model.class_prior_
means = model.theta_       # Nilai rata-rata (μ) tiap fitur per kelas
variances = model.var_     # Nilai variansi (σ²) tiap fitur per kelas

log_posteriors = {}

for c_idx, cls in enumerate(classes):
    prior_c = priors[c_idx]
    log_prior = math.log(prior_c)
    total_log_likelihood = 0.0

    print(f"\n--- [Kelas: {cls.upper()}] ---")
    print(f"Prior P({cls}) = {prior_c:.4f} | ln P({cls}) = {log_prior:.4f}")
    print(f"{'Fitur':<18} | {'x_i':>8} | {'Mean (μ)':>9} | {'Var (σ²)':>10} | {'P(x_i|C)':>10} | {'ln P(x_i|C)':>11}")
    print("-" * 80)

    for f_idx, f_name in enumerate(features):
        x_i = sample_x[f_idx]
        mu = means[c_idx, f_idx]
        var = variances[c_idx, f_idx]

        # Hitung PDF Gaussian (Likelihood)
        coeff = 1.0 / math.sqrt(2.0 * math.pi * var)
        exponent = math.exp(-((x_i - mu) ** 2) / (2.0 * var))
        likelihood = coeff * exponent

        # Hindari log(0) jika likelihood sangat kecil
        log_lik = math.log(max(likelihood, 1e-300))
        total_log_likelihood += log_lik

        print(f"{f_name:<18} | {x_i:>8.3f} | {mu:>9.3f} | {var:>10.4f} | {likelihood:>10.5f} | {log_lik:>11.4f}")

    log_post = log_prior + total_log_likelihood
    log_posteriors[cls] = log_post
    print(f">> Skor Log-Posterior [{cls.upper()}] = {log_prior:.4f} + ({total_log_likelihood:.4f}) = {log_post:.4f}")

# Normalisasi Log-Posterior ke Probabilitas (0% - 100%) menggunakan Log-Sum-Exp trick
max_log = max(log_posteriors.values())
exp_scores = {cls: math.exp(val - max_log) for cls, val in log_posteriors.items()}
sum_exp = sum(exp_scores.values())
final_probs = {cls: (val / sum_exp) * 100 for cls, val in exp_scores.items()}

manual_pred = max(final_probs, key=final_probs.get)
sklearn_probs = model.predict_proba([sample_x])[0] * 100

print("\n" + "-"*80)
print("HASIL PERBANDINGAN PROBABILITAS POSTERIOR (MANUAL vs SCIKIT-LEARN):")
for idx, cls in enumerate(classes):
    print(f"  - {cls:<10} -> Manual: {final_probs[cls]:6.2f}%  |  Scikit-Learn: {sklearn_probs[idx]:6.2f}%")

print(f"\nKesimpulan Prediksi Manual : {manual_pred.upper()}")
print(f"Label Sebenarnya           : {actual_label.upper()}")
print("="*80)

# ------------------------------------------------------------------------------
# 6. EVALUASI MODEL & CONFUSION MATRIX
# ------------------------------------------------------------------------------
acc = accuracy_score(y_test, y_pred)
print(f"\nAkurasi Keseluruhan Model: {acc * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=classes))

# Visualisasi Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=classes)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=[c.upper() for c in classes],
    yticklabels=[c.upper() for c in classes]
)
plt.title('Confusion Matrix - Pemetaan Preferensi Musik (Gaussian Naive Bayes)', fontsize=13, pad=12)
plt.xlabel('Prediksi Sistem', fontsize=11)
plt.ylabel('Preferensi Sebenarnya', fontsize=11)
plt.tight_layout()
plt.show()

# ------------------------------------------------------------------------------
# 7. SIMULASI PEMETAAN PREFERENSI PENGGUNA BARU
# ------------------------------------------------------------------------------
def petakan_preferensi_pengguna(danceability, energy, loudness, speechiness,
                                acousticness, instrumentalness, valence, tempo):
    input_data = pd.DataFrame([[
        danceability, energy, loudness, speechiness,
        acousticness, instrumentalness, valence, tempo
    ]], columns=features)

    prediksi = model.predict(input_data)[0]
    probabilitas = model.predict_proba(input_data)[0]

    print("\n--- HASIL SIMULASI PEMETAAN PREFERENSI PENGGUNA ---")
    print(f"Rekomendasi Kategori Musik: {prediksi.upper()}")
    print("Detail Probabilitas Kecocokan:")
    for cls, prob in sorted(zip(classes, probabilitas), key=lambda x: x[1], reverse=True):
        print(f"  - {cls:<10}: {prob*100:.2f}%")

# Contoh simulasi: Pengguna suka musik santai, akustik tinggi, energi rendah
petakan_preferensi_pengguna(
    danceability=0.55,
    energy=0.30,
    loudness=-11.5,
    speechiness=0.04,
    acousticness=0.85,
    instrumentalness=0.05,
    valence=0.45,
    tempo=95.0
)