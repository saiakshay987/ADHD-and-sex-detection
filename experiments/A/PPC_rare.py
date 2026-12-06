"""PP-C: rare-level grouping (levels seen in fewer than 10 training children -> 'rare', then one-hot)."""
from experiments.A.common import SETTINGS, meta_row

if __name__ == "__main__":
    meta_row("PPC-lr-rare", f"Logistic regression, metadata, rare-level grouping then one-hot; {SETTINGS}",
             model="lr", encode="rare")
