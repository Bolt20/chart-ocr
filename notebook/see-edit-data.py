import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # import library
    """)
    return


@app.cell
def _():
    import hashlib
    import sys
    from pathlib import Path
    from typing import cast

    import marimo as mo
    import pandas as pd
    import pyarrow.parquet as pq

    ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(ROOT / "src"))
    from config import Experiment
    from splitting import ChartQADataset, PlotQADataset, SplitBuilder

    return (
        ChartQADataset,
        Experiment,
        PlotQADataset,
        ROOT,
        SplitBuilder,
        cast,
        hashlib,
        mo,
        pd,
        pq,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Import data
    """)
    return


@app.cell
def _(Experiment, ROOT):
    cfg = Experiment(name="v0").data        # nilai bawaan config.py; nanti bisa Experiment.load("configs/v0.json")
    RAW = ROOT / cfg.raw
    return RAW, cfg


@app.cell
def _(RAW, mo, pd):
    files = pd.DataFrame(
        [
            (d.name, str(p.relative_to(d)), p.suffix.lower() or "(none)", p.stat().st_size / 2**20)
            for d in sorted(RAW.iterdir()) if d.is_dir()
            for p in d.rglob("*") if p.is_file()
        ],
        columns = ["dataset", "path", "ext", "mb"]
    )
    mo.md(f"{RAW} : **{len(files)} files**, **{files.mb.sum():.0f} MB**")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## ChartQA
    """)
    return


@app.cell
def _(RAW, pd):
    CQA = RAW/"chartqa"/"ChartQA Dataset"

    name_splits = ["train", "val", "test"]
    baris = []

    for split in name_splits:
        folder_png_cqa = CQA/split/"png"
        for file_png_cqa in sorted(folder_png_cqa.glob("*.png")):
            id_chart_cqa = file_png_cqa.stem
            file_csv_cqa = CQA/split/"tables"/f"{id_chart_cqa}.csv"
            baris.append(
                (split, id_chart_cqa, file_png_cqa, file_csv_cqa)
            )

    chartqa = pd.DataFrame(
        baris,
        columns = ["split", "id", "png", "csv"]
    )
    return (chartqa,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    simple code:
    ```
    chartqa = pd.DataFrame(
        [(s, p.stem, p, CQA / s / "tables" / f"{p.stem}.csv")
         for s in ["train", "val", "test"] for p in sorted((CQA / s / "png").glob("*.png"))],
        columns=["split", "id", "png", "csv"],
    )
    """)
    return


@app.cell
def _(chartqa):
    chartqa
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## PlotQA
    """)
    return


@app.cell
def _(RAW, pd, pq):
    folder_plotqa = RAW/"plotqa"/"data"
    file_parquet_pqa = sorted(folder_plotqa.glob("*.parquet"))

    semua_in_pqa = []
    for f in file_parquet_pqa:
        tabel_pqa = pq.read_table(f, columns = ["text"]).to_pandas()
        tabel_pqa["split"] = f.name.split("-")[0]
        tabel_pqa["file"] = f.name
        tabel_pqa["row"] = range(len(tabel_pqa))
        semua_in_pqa.append(tabel_pqa)

    plotqa = pd.concat(semua_in_pqa)
    return folder_plotqa, plotqa


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    simple code:
    ```
    files = sorted((ROOT / "data" / "raw" / "plotqa" / "data").glob("*.parquet"))
    plotqa = pd.concat(
        pq.read_table(f, columns=["text"]).to_pandas()
          .assign(split=f.name.split("-")[0], file=f.name, row=lambda d: range(len(d)))
        for f in files
    )
    plotqa.groupby("split").size()
    """)
    return


@app.cell
def _(plotqa):
    plotqa
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Visulasasi
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## ChartQA
    """)
    return


@app.cell
def _(chartqa, mo):
    pilih_chartqa = mo.ui.table(chartqa, selection  = "single", page_size = 10)
    pilih_chartqa
    return (pilih_chartqa,)


@app.cell
def _(cast, mo, pd, pilih_chartqa):
    mo.stop(len(pilih_chartqa.value) == 0, mo.md("Klik satu baris di tabel di atas"))
    pilihan_chartqa = cast(pd.DataFrame, pilih_chartqa.value)

    baris_chartqa = pilihan_chartqa.iloc[0]
    tabel_chartqa = pd.read_csv(baris_chartqa["csv"])
    tabel_chartqa.columns = tabel_chartqa.columns.astype(str) 

    mo.hstack(
        [mo.image(baris_chartqa["png"], width=520), mo.ui.table(tabel_chartqa, selection=None)],
        align="start", gap=2,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## PlotQA
    """)
    return


@app.cell
def _(folder_plotqa, pq):
    def ambil_plotqa(nama_file, nomor_baris):
        pf = pq.ParquetFile(folder_plotqa/nama_file)
        awal = 0

        for g in range(pf.num_row_groups):
            jumlah = pf.metadata.row_group(g).num_rows
            if nomor_baris < awal + jumlah:
                grup = pf.read_row_group(g, columns=["image", "text"]).to_pandas()
                return grup.iloc[nomor_baris - awal]
            awal += jumlah

        raise IndexError(f"baris {nomor_baris} tidak ada di {nama_file}")

    return (ambil_plotqa,)


@app.cell
def _(mo, plotqa):
    pilih_plotqa = mo.ui.table(plotqa.drop(columns = "text"), selection="single", page_size = 10)
    pilih_plotqa
    return (pilih_plotqa,)


@app.cell
def _(ambil_plotqa, cast, mo, pd, pilih_plotqa):
    mo.stop(len(pilih_plotqa.value) == 0, mo.md("Klik satu baris di tabel di atas"))
    pilihan_plotqa = cast(pd.DataFrame, pilih_plotqa.value)

    baris_plotqa = pilihan_plotqa.iloc[0]                  # berisi split, file, row
    plot_plotqa = ambil_plotqa(baris_plotqa["file"], baris_plotqa["row"])

    gambar_plotqa = mo.image(plot_plotqa["image"]["bytes"], width=520)
    teks_plotqa = mo.md(f"```\n{plot_plotqa['text']}\n```")

    mo.hstack([gambar_plotqa, teks_plotqa], align="start", gap=2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Cleaning
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## ChartQA
    """)
    return


@app.cell
def _(chartqa, hashlib):
    def hash_file(file_path):
        return hashlib.md5(file_path.read_bytes()).hexdigest()

    hash_csv_cqa = chartqa["csv"].map(hash_file)
    hitung_csv_cqa = chartqa.groupby(hash_csv_cqa)["split"].agg(jumlah="size", split_berbeda="nunique")

    print("csv duplikat :", (hitung_csv_cqa["jumlah"] > 1).sum())
    print("lintas split :", (hitung_csv_cqa["split_berbeda"] > 1).sum())
    return (hash_csv_cqa,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    bersihkan
    """)
    return


@app.cell
def _(chartqa, hash_csv_cqa):
    prioritas_cqa = {"train":0, "val":1, "test":2}

    chartqa_hash = chartqa.assign(hash=hash_csv_cqa, prioritas=chartqa["split"].map(prioritas_cqa))
    urut_cqa = chartqa_hash.sort_values("prioritas", kind="stable")
    chartqa_bersih = urut_cqa.drop_duplicates("hash", keep="first")
    return (chartqa_bersih,)


@app.cell
def _(chartqa, chartqa_bersih):
    print("sebelum :", len(chartqa))
    print("sesudah :", len(chartqa_bersih))
    print("dibuang :", len(chartqa) - len(chartqa_bersih))
    chartqa_bersih.groupby("split").size()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## PlotQA
    """)
    return


@app.cell
def _(plotqa):
    hitung_text = plotqa.groupby("text")["split"].agg(jumlah="size", split_berbeda="nunique")

    duplikat_plotqa = hitung_text[hitung_text["jumlah"] > 1]            # muncul lebih dari sekali
    lintas_plotqa = hitung_text[hitung_text["split_berbeda"] > 1]       # muncul di lebih dari satu split

    print("text duplikat   :", len(duplikat_plotqa))
    print("lintas split    :", len(lintas_plotqa))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    bersihkan
    """)
    return


@app.cell
def _(plotqa):
    prioritas_pqa = {"train":0, "validation":1, "test":2}

    urut_p = plotqa.assign(prioritas=plotqa["split"].map(prioritas_pqa)).sort_values("prioritas", kind="stable")
    plotqa_bersih = urut_p.drop_duplicates("text", keep="first")
    return (plotqa_bersih,)


@app.cell
def _(plotqa, plotqa_bersih):
    print("dibuang :", len(plotqa) - len(plotqa_bersih))
    plotqa_bersih.groupby("split").size()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Splitting data
    """)
    return


@app.cell
def _(RAW):
    folder = RAW / "plotqa" / "data"                         # persis seperti yang dikirim ke PlotQADataset

    print("jalur   :", repr(str(folder)))                    # repr menampilkan spasi atau karakter tersembunyi
    print("ada     :", folder.exists(), "| folder:", folder.is_dir())
    print("isi     :", [p.name for p in folder.iterdir()])
    print("parquet :", len(list(folder.glob("*.parquet"))))
    return


@app.cell
def _(ChartQADataset, PlotQADataset, RAW, SplitBuilder, cfg):
    builder = SplitBuilder(
        ChartQADataset(RAW / "chartqa" / "ChartQA Dataset"),
        PlotQADataset(RAW / "plotqa" / "data"),
        train_filler=cfg.train_filler,
        val_total=cfg.val_total,
        test_total=cfg.test_total,
        seed=cfg.seed,
    )

    splitting_data = builder.build()
    {s: len(v) for s, v in splitting_data.items()}, builder.dropped    # jumlah per split, dan jumlah duplikat yang dibuang
    return builder, splitting_data


@app.cell
def _(builder, pd, splitting_data):
    _ids_terpilih = [i for ids in splitting_data.values() for i in ids]

    chosen =builder.frame[builder.frame["id"].isin(_ids_terpilih)]
    pd.crosstab([chosen["official_split"], chosen["source"]], chosen["kind"])
    return


@app.cell
def _(ROOT, builder, cfg, splitting_data):
    builder.save(splitting_data, ROOT / cfg.split_file)
    return


@app.cell
def _(ROOT, builder, cfg, splitting_data):
    folder_images = ROOT / cfg.images
    builder.export(splitting_data, folder_images, folder_images)   # gambar dan tabel di folder yang sama
    return (folder_images,)


@app.cell
def _(folder_images, pd, splitting_data):
    # setiap sumber harus punya pasangan: ChartQA png = csv, PlotQA png = txt
    hitung_export = pd.DataFrame({
        s: {
            "chartqa png": len(list((folder_images / s).glob("chartqa_*.png"))),
            "chartqa csv": len(list((folder_images / s).glob("chartqa_*.csv"))),
            "plotqa png":  len(list((folder_images / s).glob("plotqa_*.png"))),
            "plotqa txt":  len(list((folder_images / s).glob("plotqa_*.txt"))),
        }
        for s in splitting_data
    })
    hitung_export
    return


@app.cell
def _(folder_images):
    # format byte gambar PlotQA harus PNG; kalau bukan, ekstensi .png di export salah
    _contoh = next((folder_images / "train").glob("plotqa_*.png"))
    _contoh.read_bytes()[:4] == b"\x89PNG"
    return


if __name__ == "__main__":
    app.run()
