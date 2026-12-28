"""Transfer from historical-only training priors to the issued SENSE foundation model."""

from compare import *


def run():
    configure()
    meta, f = dataset("nhs", "test")
    d = {}
    for name in ("history_only", "calendar_only", "diverse"):
        for method in ("residual", "transport"):
            d[name + "_" + method] = stats(
                np.mean(trained(f, "nhs_" + name, method), 0), f["target"]
            )
    for name, p in models("nhs", meta, f, [1344]):
        d[name] = stats(p, f["target"])
    refs = [
        "issued",
        "tree_x",
        "residual",
        "transport",
        "new_1344",
        "simulated",
        "history_only_transport",
        "calendar_only_transport",
    ]
    tab = summarize("nhs", meta, d, "scores/nhs_proxy.csv", refs)
    print(
        tab.query('ref=="transport" and metric=="crps"')[
            ["method", "mean", "diff", "low", "high", "negative"]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
