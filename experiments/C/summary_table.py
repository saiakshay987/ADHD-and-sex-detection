"""Print every C row in Table 1 format (markdown), in natural exp_id order."""
from src.results import load_rows


def table() -> str:
    lines = ["| Model | ADHD F1 (weighted) | Sex F1 (weighted) | Project score | ADHD acc | Sex acc | weights / threshold |",
             "|---|---|---|---|---|---|---|"]
    for r in load_rows():
        if r["owner"] != "C":
            continue
        m, s, st = r["mean"], r["sd"], r["settings"]
        pm = lambda k: f"{m[k]:.3f} ± {s[k]:.3f}"  # noqa: E731
        lines.append(f"| {r['exp_id']}: {r['description']} | {pm('f1_adhd')} | {pm('f1_sex')} | {pm('score')} | "
                     f"{m['acc_adhd']:.3f} | {m['acc_sex']:.3f} | {st['sample_weight']} / {st['threshold']} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table())
