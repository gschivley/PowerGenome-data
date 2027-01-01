"""Hourly ERA5 weather by state from the NSF NCAR mirror on AWS (anonymous): data/weather/era5ncar_{ST}.parquet.

    uv run --with s3fs python fetch_weather.py    # December 2006 to January 2024

Each state is the weighted mean of the grid cells nearest its points in inputs/weather_points.csv: k-means clusters of
its counties by population, 2 to 8 points a state. Only the chunks of the monthly 0.25 degree files that hold those
points are downloaded.

  temperature_2m, dew_point_2m  2t, 2d (K -> degC)
  wind_speed_10m                10u, 10v (m/s, speed of the vector)
  shortwave_radiation           ssrd, W/m2 over the hour before the stamp (common.weather moves it)

Extracts are kept in data/raw/era5, so the script resumes after an interruption. Files already in data/weather are
kept unless --replace is given. --append adds later months to them, after checking the hours that overlap:

    uv run --with s3fs python fetch_weather.py --start 2025-01 --end 2026-01 --append
"""

import argparse
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BUCKET = "nsf-ncar-era5"
ANALYSIS = {"2t": ("e5.oper.an.sfc", "128_167_2t", "VAR_2T"),
            "2d": ("e5.oper.an.sfc", "128_168_2d", "VAR_2D"),
            "10u": ("e5.oper.an.sfc", "128_165_10u", "VAR_10U"),
            "10v": ("e5.oper.an.sfc", "128_166_10v", "VAR_10V")}
SSRD = ("e5.oper.fc.sfc.accumu", "128_169_ssrd", "SSRD")


def files_for(fs, stream, code, period):
    prefix = f"{BUCKET}/{stream}/{period.year}{period.month:02d}"
    matches = sorted(p for p in fs.ls(prefix) if f".{code}.ll025sc." in p)
    if not matches:
        raise ValueError(f"No {code} files under {prefix}")
    return matches


def read_points(fs, path, var, rows, cols, threads):
    """Values at grid cells (rows, cols): array of shape dataset.shape[:-2] + (n_points,), plus times."""
    with fs.open(path, "rb", block_size=2**20, cache_type="readahead") as fo, h5py.File(fo, "r") as f:
        d = f[var]
        plist = d.id.get_create_plist()
        filters = [plist.get_filter(i)[0] for i in range(plist.get_nfilters())]
        if filters != [h5py.h5z.FILTER_SHUFFLE, h5py.h5z.FILTER_DEFLATE] or d.dtype != np.float32:
            raise ValueError(f"Unexpected encoding in {path}: {filters} {d.dtype}")
        chunks, shape = d.chunks, d.shape
        cy, cx = chunks[-2:]
        need = {(r // cy, c // cx) for r, c in zip(rows, cols)}
        infos = []
        d.id.chunk_iter(lambda i: infos.append(i)
                        if (i.chunk_offset[-2] // cy, i.chunk_offset[-1] // cx) in need else None)
        stamps = f["utc_date"][:]
        hours = f["forecast_hour"][:] if "forecast_hour" in f else None

    def get(info):
        raw = fs.cat_file(path, start=info.byte_offset, end=info.byte_offset + info.size)
        flat = np.frombuffer(zlib.decompress(raw), dtype=np.uint8).reshape(4, -1).T.copy()
        return info.chunk_offset, flat.view("<f4").reshape(chunks)

    out = np.full(shape[:-2] + (len(rows),), np.nan, dtype=np.float32)
    with ThreadPoolExecutor(threads) as ex:
        for offset, block in ex.map(get, infos):
            lead = tuple(slice(o, min(o + c, s)) for o, c, s in zip(offset[:-2], chunks[:-2], shape[:-2]))
            trim = tuple(slice(0, sl.stop - sl.start) for sl in lead)
            y0, x0 = offset[-2:]
            for j, (r, c) in enumerate(zip(rows, cols)):
                if y0 <= r < y0 + cy and x0 <= c < x0 + cx:
                    out[lead + (j,)] = block[trim + (r - y0, c - x0)]
    if np.isnan(out).any():
        raise ValueError(f"Missing cells in {path}")
    times = pd.to_datetime(stamps.astype(str), format="%Y%m%d%H", utc=True)
    return out, times, hours


def file_jobs(fs, period, raw_dir):
    """(cache path, s3 path, variable) for each of the month's files not yet extracted."""
    tag = f"{period.year}{period.month:02d}"
    jobs = [(raw_dir / f"{key}_{tag}.parquet", path, var) for key, (stream, code, var) in ANALYSIS.items()
            for (path,) in [files_for(fs, stream, code, period)]]
    # Solar: forecast files start at 06 UTC on the 1st and 16th; the hours before 07 UTC on the
    # 1st come from the previous month's second file, read with that month.
    jobs += [(raw_dir / f"ssrd{n}_{tag}.parquet", path, SSRD[2])
             for n, path in enumerate(files_for(fs, *SSRD[:2], period))]
    return [job for job in jobs if not job[0].exists()]


def extract_file(fs, out, path, var, rows, cols, threads):
    values, times, hours = read_points(fs, path, var, rows, cols, threads)
    if hours is None:
        frame = pd.DataFrame(values, index=times)
    else:  # hourly accumulation for the hour ending at init + forecast_hour
        valid = (times.values[:, None] + pd.to_timedelta(hours, "h").values[None, :]).ravel()
        frame = pd.DataFrame(values.reshape(-1, len(rows)) / 3600.0,
                             index=pd.DatetimeIndex(valid).tz_localize("UTC"))
    frame.columns = frame.columns.astype(str)
    frame.to_parquet(out)
    print(f"{out.name}", flush=True)


def load_month(period, raw_dir):
    tag = f"{period.year}{period.month:02d}"
    f = {key: pd.read_parquet(raw_dir / f"{key}_{tag}.parquet") for key in ANALYSIS}
    frame = pd.concat({"temperature_2m": f["2t"] - 273.15, "dew_point_2m": f["2d"] - 273.15,
                       "wind_speed_10m": np.hypot(f["10u"], f["10v"])}, axis=1)
    frame.columns = [f"{v}|{p}" for v, p in frame.columns]
    ghi = pd.concat(pd.read_parquet(path) for path in sorted(raw_dir.glob(f"ssrd*_{tag}.parquet"))).clip(lower=0)
    ghi.columns = [f"shortwave_radiation|{p}" for p in ghi.columns]
    return frame, ghi


def append(old, new, name):
    """`old` followed by the later hours of `new`. The two must overlap and agree."""
    both = old.index.intersection(new.index)
    if not len(both) or not np.allclose(old.loc[both], new.loc[both, old.columns], atol=1e-3, rtol=1e-5):
        raise ValueError(f"{name}: the new hours do not continue the old ones")
    return pd.concat([old, new.loc[new.index > old.index[-1], old.columns]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2006-12")
    parser.add_argument("--end", default="2024-01")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--files-parallel", type=int, default=32)
    parser.add_argument("--out", type=Path, default=HERE / "data/weather")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--append", action="store_true", help="add later hours to the files in --out")
    args = parser.parse_args()
    import s3fs
    fs = s3fs.S3FileSystem(anon=True)
    raw_dir = HERE / "data/raw/era5"
    raw_dir.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    points = pd.read_csv(HERE / "inputs/weather_points.csv", comment="#")
    # ERA5 grid: latitude 90..-90, longitude 0..359.75, 0.25 deg.
    points["row"] = np.rint((90 - points["lat"]) / 0.25).astype(int)
    points["col"] = np.rint((points["lon"] % 360) / 0.25).astype(int) % 1440
    rows, cols = points["row"].to_numpy(), points["col"].to_numpy()

    months = pd.period_range(args.start, args.end, freq="M")
    with ThreadPoolExecutor(8) as ex:
        jobs = [job for month_jobs in ex.map(lambda p: file_jobs(fs, p, raw_dir), months) for job in month_jobs]
    print(f"{len(jobs)} files to extract", flush=True)
    # One queue of files, so index reads (many small requests) overlap chunk downloads.
    with ThreadPoolExecutor(args.files_parallel) as ex:
        for _ in ex.map(lambda job: extract_file(fs, *job, rows, cols, args.threads), jobs):
            pass

    loaded = [load_month(p, raw_dir) for p in months]
    base = pd.concat(frame for frame, _ in loaded)
    ghi = pd.concat(g for _, g in loaded)
    base = base[~base.index.duplicated()].sort_index()
    ghi = ghi[~ghi.index.duplicated()].sort_index()
    raw = base.join(ghi, how="inner")
    if (raw.index.to_series().diff().dropna() != pd.Timedelta("1h")).any():
        raise ValueError("Gaps in the hourly series")
    for state in points["state"].unique():
        path = args.out / f"era5ncar_{state}.parquet"
        if path.exists() and not (args.replace or args.append):
            continue
        grp = points[points["state"] == state]
        frame = pd.DataFrame({var: raw[[f"{var}|{i}" for i in grp.index]].to_numpy() @ grp["weight"].to_numpy()
                              for var in ["temperature_2m", "dew_point_2m", "shortwave_radiation",
                                          "wind_speed_10m"]}, index=raw.index.rename("time"))
        if args.append:
            frame = append(pd.read_parquet(path), frame, state)
        frame.to_parquet(path)
    print(f"wrote {points['state'].nunique()} states, {raw.index[0]} to {raw.index[-1]}")


if __name__ == "__main__":
    main()
