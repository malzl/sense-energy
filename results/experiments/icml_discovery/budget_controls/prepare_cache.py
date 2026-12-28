"""Optional regeneration from the original public data and pin-checked CPU checkpoint."""

from paired import EXTENDED, TASKS, ad, np, rp


def main():
    directory = rp.CACHE.resolve()
    if not directory.is_relative_to("/tmp") or directory.name in ("tmp", ""):
        raise ValueError("Set RUN_CACHE to a new private subdirectory of /tmp")
    if any(directory.glob("chronos_*")):
        raise FileExistsError("Use a new private cache or reuse the existing cache with paired.py")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    rp.configure()
    pipeline = ad.cc.pipeline()
    # Redirect the upstream fev chronology output only. Its data sources retain their paths.
    ad.cc.HERE = directory
    for task in TASKS:
        if task in EXTENDED:
            data = ad.panels(task, pipeline, with_levels=True)
        else:
            data = ad.cc.panels(task, pipeline)
        for part, (meta, h, _, y) in zip(("train", "test"), data, strict=True):
            np.savez(directory / f"chronos_{task}_{part}_x.npz", h=h, y=y)
            meta.to_csv(directory / f"chronos_{task}_{part}_meta.csv", index=False)


if __name__ == "__main__":
    main()
