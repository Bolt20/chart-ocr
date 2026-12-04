# chart-ocr

Proyek untuk mengekstrak teks dan data dari gambar chart.

## Komponen

| Peran | Alat/model |
|---|---|
| OCR (judul, label sumbu, legenda, angka) | PP-OCRv6 lewat PaddleOCR |
| Chart-to-table (chart → tabel data) | Qwen3-VL |

## Alur

1. **OCR**: gambar chart → PaddleOCR (PP-OCRv6) → teks + bounding box.
2. **Chart-to-table**: gambar chart → Qwen3-VL → tabel data.

## Baseline

Belum ditentukan.

## Status

Tahap awal, belum ada kode. Instalasi, cara menjalankan, dan evaluasi akan ditambahkan seiring pengembangan.
