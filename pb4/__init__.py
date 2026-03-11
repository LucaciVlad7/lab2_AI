import numpy as np
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from PIL import Image
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
import os
from collections import Counter
from pathlib import Path

NLTK_DATA_DIR = Path(__file__).resolve().parent.parent / "nltk_data"
NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)
if str(NLTK_DATA_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DATA_DIR))
nltk.download('punkt',     download_dir=str(NLTK_DATA_DIR), quiet=True)
nltk.download('punkt_tab', download_dir=str(NLTK_DATA_DIR), quiet=True)

BASE      = Path(__file__).resolve().parent.parent
CSV_PATH  = BASE / "pb1" / "surveyDataSience.csv"
IMG_PATH  = BASE / "pb2" / "images" / "Turing.webp"
TEXT_PATH = BASE / "pb3" / "data"   / "texts.txt"

#1
df = pd.read_csv(CSV_PATH, low_memory=False).iloc[1:].reset_index(drop=True)

map_q6 = {
    "I have never written code": 0,
    "< 1 years": 0.5, "1-3 years": 2, "3-5 years": 4,
    "5-10 years": 7.5, "10-20 years": 15, "20+ years": 25,
}
df["code_years"] = df["Q6"].map(map_q6)

def edu_years_map(x):
    if pd.isna(x): return np.nan
    if "Bachelor" in x: return 3
    if "Master"   in x: return 5
    if "Doctoral" in x or "Professional doctorate" in x: return 8
    return np.nan

df["edu_years"] = df["Q4"].apply(edu_years_map)

tab = df[['edu_years', 'code_years']].dropna().copy()

# 1a. Min-Max  →  [0, 1]
for col in ['edu_years', 'code_years']:
    cmin, cmax = tab[col].min(), tab[col].max()
    tab[f'{col}_minmax'] = (tab[col] - cmin) / (cmax - cmin)

# 1b. Clipping  →  cap la percentila 95 (elimină outlieri)
clip_edu  = tab['edu_years'].quantile(0.95)
clip_code = tab['code_years'].quantile(0.95)
tab['edu_clipped']  = tab['edu_years'].clip(upper=clip_edu)
tab['code_clipped'] = tab['code_years'].clip(upper=clip_code)

# 1c. Logarithmic  →  log(x + 1)  (evităm log(0))
tab['edu_log']  = np.log1p(tab['edu_years'])
tab['code_log'] = np.log1p(tab['code_years'])

print("═" * 60)
print("PROBLEMA 1 – Normalizare date tabelare")
print("═" * 60)
print("\n► Min-Max [0,1]:")
print(tab[['edu_years','edu_years_minmax','code_years','code_years_minmax']].head())
print(f"\n► Clipping (prag edu={clip_edu:.1f} ani, cod={clip_code:.1f} ani):")
print(tab[['edu_years','edu_clipped','code_years','code_clipped']].head())
print("\n► Logarithmic log(x+1):")
print(tab[['edu_years','edu_log','code_years','code_log']].head())

# Vizualizare Problema 1
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
fig.suptitle("Problema 1 – Normalizare ani studii și vechime programare", fontsize=13)

for row, (orig, short, label) in enumerate([
    ('edu_years', 'edu', 'Ani studii'),
    ('code_years', 'code', 'Ani cod')
]):
    axes[row, 0].hist(tab[orig],                   bins=20, color='steelblue',  edgecolor='white')
    axes[row, 0].set_title(f"{label} – Original")
    axes[row, 1].hist(tab[f'{orig}_minmax'],        bins=20, color='seagreen',   edgecolor='white')
    axes[row, 1].set_title(f"{label} – Min-Max [0,1]")
    axes[row, 2].hist(tab[f'{short}_clipped'], bins=20, color='orchid', edgecolor='white')
    axes[row, 2].set_title(f"{label} – Clipping")
    axes[row, 3].hist(tab[f'{short}_log'], bins=20, color='darkorange', edgecolor='white')
    axes[row, 3].set_title(f"{label} – Log(x+1)")

plt.tight_layout()
out1 = Path(__file__).resolve().parent / "pb4_prob1_normalizare.png"
plt.savefig(out1, dpi=120)
plt.show()
print(f"\nGrafic salvat: {out1}")

#2
img_array = np.array(Image.open(IMG_PATH).convert('RGB').resize((128, 128))).astype(float)

# 2a. Min-Max  →  [0, 1]   (echivalent cu împărțire la 255 pentru imagini RGB)
img_minmax = (img_array - img_array.min()) / (img_array.max() - img_array.min())

# 2b. Clipping  →  cap la percentila 95 a pixelilor, apoi rescalare [0,1]
clip_px  = np.percentile(img_array, 95)
img_clip = np.clip(img_array, 0, clip_px) / clip_px

# 2c. Logarithmic  →  log(x + 1), rescalat la [0,1]
img_log_raw = np.log1p(img_array)
img_log     = img_log_raw / img_log_raw.max()

print("\n" + "═" * 60)
print("PROBLEMA 2 – Normalizare pixeli imagine (Turing.webp)")
print("═" * 60)
print(f"Pixel (0,0,0) original : {img_array[0,0,0]:.1f}")
print(f"Pixel (0,0,0) Min-Max  : {img_minmax[0,0,0]:.4f}")
print(f"Pixel (0,0,0) Clipping : {img_clip[0,0,0]:.4f}  (prag={clip_px:.1f})")
print(f"Pixel (0,0,0) Log      : {img_log[0,0,0]:.4f}")

# Vizualizare Problema 2
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Problema 2 – Normalizare valori pixeli imagine", fontsize=13)

titles   = ["Original (0-255)", "Min-Max [0,1]", "Clipping [0,1]", "Log [0,1]"]
arrays   = [img_array,          img_minmax,       img_clip,          img_log]
colors   = ['steelblue',        'seagreen',       'orchid',          'darkorange']

# Histograme
for i, (arr, title, color) in enumerate(zip(arrays[:3], titles[:3], colors[:3])):
    axes[0, i].hist(arr.flatten(), bins=40, color=color, edgecolor='white')
    axes[0, i].set_title(title)

# Imagini
for i, (arr, title) in enumerate(zip(arrays[1:4], titles[1:4])):
    axes[1, i].imshow(np.clip(arr, 0, 1))
    axes[1, i].set_title(title)
    axes[1, i].axis('off')

plt.tight_layout()
out2 = Path(__file__).resolve().parent / "pb4_prob2_normalizare.png"
plt.savefig(out2, dpi=120)
plt.show()
print(f"Grafic salvat: {out2}")

#3
with open(TEXT_PATH, 'r', encoding='utf-8') as f:
    full_text = f.read()

sentences = sent_tokenize(full_text)

print("\n" + "═" * 60)
print("PROBLEMA 3 – Normalizare frecvență cuvinte per propoziție")
print("═" * 60)

all_tf_minmax = []
all_tf_clip   = []
all_tf_log    = []

for idx, sent in enumerate(sentences[:5], 1):   # primele 5
    tokens = [t.lower() for t in word_tokenize(sent) if t.isalnum()]
    if not tokens:
        continue
    counts = Counter(tokens)
    total  = len(tokens)

    # 3a. TF (Min-Max) – raportul fiecărui cuvant la nr total de tokeni
    tf_vals = np.array(list(counts.values()), dtype=float)
    tf_minmax = (tf_vals - tf_vals.min()) / (tf_vals.max() - tf_vals.min() + 1e-9)

    # 3b. Clipping – cap la frecventa mediana (elimina cuvinte prea dominante)
    clip_freq = np.median(tf_vals) if len(tf_vals) > 1 else tf_vals[0]
    tf_clip   = np.clip(tf_vals, 0, clip_freq) / (clip_freq + 1e-9)

    # 3c. Logarithmic – log(count + 1)
    tf_log = np.log1p(tf_vals)

    all_tf_minmax.extend(tf_minmax.tolist())
    all_tf_clip.extend(tf_clip.tolist())
    all_tf_log.extend(tf_log.tolist())

    print(f"\nPropoziție {idx}: \"{sent[:70]}...\"" if len(sent) > 70 else f"\nPropoziție {idx}: \"{sent}\"")
    print(f"  {'Cuvânt':<15} {'Count':>6}  {'Min-Max':>8}  {'Clipping':>9}  {'Log':>6}")
    for word, cnt, mm, cl, lg in zip(
        counts.keys(), tf_vals, tf_minmax, tf_clip, tf_log
    ):
        print(f"  {word:<15} {cnt:>6.0f}  {mm:>8.4f}  {cl:>9.4f}  {lg:>6.4f}")

# Vizualizare Problema 3
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Problema 3 – Normalizare frecvență cuvinte (primele 5 propoziții)", fontsize=13)

axes[0].bar(range(len(all_tf_minmax)), all_tf_minmax, color='seagreen')
axes[0].set_title("Min-Max [0,1]"); axes[0].set_xlabel("Index cuvânt")

axes[1].bar(range(len(all_tf_clip)),   all_tf_clip,   color='orchid')
axes[1].set_title("Clipping [0,1]");  axes[1].set_xlabel("Index cuvânt")

axes[2].bar(range(len(all_tf_log)),    all_tf_log,    color='darkorange')
axes[2].set_title("Log(count+1)");    axes[2].set_xlabel("Index cuvânt")

plt.tight_layout()
out3 = Path(__file__).resolve().parent / "pb4_prob3_normalizare.png"
plt.savefig(out3, dpi=120)
plt.show()
print(f"\nGrafic salvat: {out3}")
