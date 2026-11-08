# Fase B — Protokol Varian Prompt (masked, tanpa inferensi baru di sebelum GPU)

Menjawab M6/Q5 (prompt confound) dan M1/Q1 (truncation budget). Konvensi diwarisi
persis dari `04d_masked_inference.ipynb` sehingga hasil lama & baru bisa dipasangkan
index-demi-index (baris, seed, urutan, kolom identik).

## Desain satu-faktor (4 run)

| Run | Perubahan vs kondisi lain | Isolasi | Ukuran |
|---|---|---|---|
| `b1_budget200` | teks B′ **eksak**; `max_new_tokens` 50→200 | efek budget/truncation (M1/Q1) | 15.000 |
| `b2_neutral` | teks B′ tanpa kalimat "based on **metadata**" | priming kondisi (M6) | 15.000 |
| `b3_constrained` | instruksi akhir → "Reply with exactly one digit… nothing else" | kegagalan format/truncation | 15.000 |
| `b4_fewshot` | 3 contoh (metadata → Rating: N) di luar 1.500 eval | in-context lift | 15.000 |

Keputusan protokol (terkunci):
1. **Semua run Fase B memakai `max_new_tokens=200`** → perbandingan antar-varian
   dilakukan terhadap `b1_budget200` (bukan terhadap run lama 50-token), sehingga
   efek wording tidak tertukar dengan efek truncation.
2. **b4 few-shot bebas leak** contoh dari streaming `dataset raw/`, pasangan
   (user_id, product/business) yang ada di 1.500 eval DIKECUALIKAN; contoh dibekukan
   di `fewshot_examples.json` (seed 42, rating 1/3/5, tanpa teks review — masked format),
   sha256 dicetak untuk paragraf reproducibility. Hash terkunci: `33eed8c4cb5aca42`;
   tiap contoh menyimpan `audit_ids` (user_id + product/business_id) yang sudah
   diverifikasi berada DI LUAR 1.500 baris evaluasi, sehingga kebebasan leak bisa diaudit independen.
3. **Parsing resmi tetap `analysis/parsers.py`** dari `raw` tersimpan (4 aturan);
   regex di skrip inference hanya sanity-check cepat.
4. Greedy (`do_sample=False`) + `add_generation_prompt=True` — sama dengan run lama;
   caveat NF4-non-bit-reproducible tetap belum diterapkan.

## Urutan eksekusi (Colab T4)

```bash
# 0) LOKAL, sekali — SUDAH selesai & dibekukan ke dalam notebook
#    (python3 fase_b/make_fewshot_examples.py --datasets amazon yelp)
```

Budget: 4 × 15.000 = **60.000 inferensi** (5 model × 2 dataset × 1.500).

Semua eksekusi GPU lewat **satu file**: `05_faseb_variants.ipynb` — **di root proyek**, bukan di
folder `fase_b/` (nomor 05 menyambung sekuens notebook utama 01…04d; Colab runtime T4).
Registry varian + contoh few-shot dilengkapi dalam notebook → tidak perlu mengunggah folder
`fase_b/`; cukup data masked (`preprocessed/`) dan cache model di Drive. Ubah `VARIANT`
mulai sesuai list `VARIANTS_TO_RUN` di sel 3 (b1 → b2 → b3 → b4); tidak perlu edit data-type per varian.
Jalankan **Run All sekali** — empat varian berjalan berurutan. Colab terputus? Run All lagi:
varian yang sudah 1.500/1.500 di-SKIP otomatis dan baris sisanya dilanjut dari parts
terakhir (resume idempotent, tanpa file yang tertimpa). `05_faseb_inference.py` dihapus — notebook adalah
satu-satunya jalur eksekusi (tidak ada risiko dua salinan kode berbeda).
Smoke test 5 sampel/dataset/model berjalan otomatis sebelum full run.
ETA: pegang dari run masked lama pada 50 token dan skala ±2–4× untuk 200 token.
`b3_constrained` biasanya jauh lebih cepat (output satu digit).

## Output

- `results/predictions_<ds>_masked_<tag>__<variant>.csv` — skema + `pattern_used`, `variant`, `max_new_tokens`
- `results/parts_faseb/<variant>/<tag>/<ds>_part_*.csv` — resume tiap 25 (idempotent)
- `results/env_versions_faseb_<tag>__<variant>.json` — versi torch/transformers/dll per run

## Pasca-run (analisis)

1. Jalankan ulang pipeline metrik/CI pada file `__<variant>`:
   garis waktu segmen 02–10 di `analysis/` bekerja pada skema kolom yang sama;
   pembanding resmi = `b1_budget200`.
2. Klaim baru yang layak masuk naskah: (a) apakah gap masked ≈ konstanta ikut
   bertahan pada wording netral; (b) berapa % parse-failure hilang pada b3;
   (c) apakah few-shot menurunkan MAE metadata-only tanpa menyeret bias.
3. Update `main.tex` M6 (Limitation 5) + letter §2/§7 setelah angka masuk.
