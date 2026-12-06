import os
import pandas as pd

d = os.path.dirname(os.path.abspath(__file__))
ev = pd.read_parquet(os.path.join(d, "dyad_events", "dyad_events"), columns=["a_idx", "b_idx", "year"])
g = ev.groupby(["a_idx", "b_idx"])
n_works, n_years = g.size(), g["year"].nunique()
print("dyads:", len(n_works))
print("share with a single joint publication:", round((n_works == 1).mean(), 4))
print("dyads with >=5 / >=8 / >=10 active years:", [(n_years >= k).sum() for k in (5, 8, 10)])