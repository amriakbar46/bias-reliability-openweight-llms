# analysis/ — skrip reproduksi angka naskah

Semua angka di `paper-progress/progress6/main.tex` yang bukan hasil inferensi LLM
dihitung ulang di sini. Jalankan dari mana saja (path dihitung dari `__file__`).

```bash
python3 analysis/01_parser_sensitivity.py     # ~4 s
python3 analysis/02_paired_tests.py           # ~11 s
python3 analysis/03_baserate.py               # ~4 s
python3 analysis/04_baselines.py              # ~90 s (SVD MovieLens)
python3 analysis/05_skill_score.py            # ~10 s
python3 analysis/06_svd_yelp.py               # ~255 s (streaming 4,3 GB)
python3 analysis/audit_numbers.py             # ~0,4 s (cek naskah vs CSV)
```

Dependensi: `numpy`, `pandas`, `scipy`, `scikit-learn` (tanpa GPU).
Data masukan: `results/predictions_*.csv`, `preprocessed/*_1500.csv`,
`dataset raw/movielens/ml-1m/ratings.dat`, `dataset raw/yelp/Yelp-JSON.zip`.

## Peta skrip → keluaran → tabel naskah

| Skrip | Keluaran | Dipakai di |
|---|---|---|
| `parsers.py` | modul parse P1/P2/bracket/conservative + `metrics()` | semua skrip lain |
| `01_parser_sensitivity.py` | `parser_sensitivity.csv`, `parser_recovered.csv`, `parser_failure_reasons.csv`, `parser_validation_main.csv` | Tabel 9, §III parser |
| `02_paired_tests.py` | `paired_within.csv`, `paired_between_model.csv`, `cross_domain.csv` | Tabel 10, Tabel 12 |
| `03_baserate.py` | `baserate_baselines.csv`, `calibration.csv`, `confusion_long.csv` | Tabel 5 (Const/Median), Gambar kalibrasi |
| `04_baselines.py` | `supervised_baselines.csv` (TF-IDF, metadata ridge, SVD MovieLens, **random_uniform_expected**) | Tabel 5 |
| `05_skill_score.py` | `skill_scores.csv` | Tabel 13 |
| `06_svd_yelp.py` | `svd_yelp.csv` | Tabel 5 (kolom SVD Yelp) |
| `07_mcnemar.py` | `mcnemar_share34.csv` | (Fase A) McNemar eksak share 3--4 — kalimat §Parser Sensitivity |
| `08_holm_sensitivity.py` | `holm_sensitivity.csv` | (Fase A) Holm/BH 4 keluarga — kalimat §IV-G + RQ3(a) |
| `09_cluster_bootstrap.py` | `cluster_bootstrap.csv` | (Fase A) CI klaster user/item — Limitasi (11) |
| `10_rho_ci.py` | `rho_ci.csv` | (Fase A) CI bootstrap ρ 15 sel — kalimat §Parser Sensitivity |
| `11_faseb_metrics.py` | `faseb_metrics.csv`, `faseb_failure_reasons.csv` | (Fase B) metrik resmi 4 varian prompt × 5 model × 2 dataset |
| `12_faseb_mcnemar.py` | `faseb_mcnemar.csv` | (Fase B) McNemar eksak share {3,4}: b2/b3/b4 vs b1_budget200 |
| `audit_numbers.py` | stdout: token angka di `main.tex` yang tidak bisa dijelaskan CSV | QA |

## Catatan metodologis

- **`random_uniform_expected`**: prediktor uniform `{1..5}` dilaporkan sebagai
  **ekspektasi eksak** atas baris evaluasi, bukan satu undian — bebas seed dan bebas
  noise sampling. Konsekuensinya `exact = 1/5` dan `share34 = 2/5` **by construction**,
  sedangkan MAE/RMSE bergantung distribusi rating.
- **SVD**: `k=32`, dilatih pada matriks **tanpa** 1.500 pasangan evaluasi (MovieLens)
  atau 1.618 baris (Yelp, termasuk duplikat). `svds` memakai start vektor acak
  internal → digit terakhir bisa berbeda antar-run (≤1e-15).
- **`audit_numbers.py`** sengaja konservatif: ia menandai token yang tidak cocok
  persis, jadi CI bound, notasi ilmiah, dan rasio turunan ikut muncul di residu.
  Residu ±120 token sudah diklasifikasi manual (lihat `revision_log.md`).
