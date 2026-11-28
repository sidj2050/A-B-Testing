"""STEP 3: Run the A/B test on the simulated users and log everything to SQLite."""
import hashlib
import sqlite3
import numpy as np
import pandas as pd
from recommenders import build_matrix, popular_items, personalized_scores, recommend_for_user

rng = np.random.default_rng(7)
EXPERIMENT = "ai_personalization_v1"
AI_COST_PER_USER = 0.002                               # dollars per AI user

items = pd.read_csv("data/items.csv")
users = pd.read_csv("data/users.csv")
history = pd.read_csv("data/history.csv")
n_users, n_items = len(users), len(items)
cat = items["category"].values
price = items["price"].values
pop_norm = items["popularity"].values / items["popularity"].max()

matrix = build_matrix(history, n_users, n_items)
scores = personalized_scores(matrix)
popular = popular_items(history, n_items)


def assign_variant(user_id):
    """Hash-based split: same user ALWAYS gets the same group."""
    h = hashlib.md5(f"{EXPERIMENT}-{user_id}".encode()).hexdigest()
    return "A" if int(h, 16) % 2 == 0 else "B"


sessions, events = [], []
for u in users.itertuples():
    variant = assign_variant(u.user_id)
    recs = popular if variant == "A" else recommend_for_user(u.user_id, matrix, scores, popular)
    load_ms = rng.normal(120 if variant == "A" else 280, 20)        # AI is slower
    bounced = rng.random() < 0.20 + (load_ms - 100) / 5000
    clicks = purchases = 0
    revenue = 0.0
    if not bounced:
        for item in recs:
            events.append((u.user_id, variant, "exposure", int(item), 0.0))
            likes = cat[item] in (u.fav1, u.fav2)
            p_click = 0.01 + 0.02 * pop_norm[item] + (0.022 if likes else 0.0)
            if rng.random() < p_click:
                clicks += 1
                events.append((u.user_id, variant, "click", int(item), 0.0))
                p_buy = 0.30 if likes else 0.10
                if rng.random() < p_buy:
                    purchases += 1
                    revenue += float(price[item])
                    events.append((u.user_id, variant, "purchase", int(item), float(price[item])))
    sessions.append((u.user_id, variant, u.user_type, u.device, round(load_ms, 1),
                     int(bounced), clicks, int(purchases > 0), revenue,
                     AI_COST_PER_USER if variant == "B" else 0.0))

con = sqlite3.connect("experiment.db")
pd.DataFrame(sessions, columns=["user_id", "variant", "user_type", "device", "load_ms",
                                "bounced", "clicks", "converted", "revenue", "ai_cost"]
             ).to_sql("sessions", con, if_exists="replace", index=False)
pd.DataFrame(events, columns=["user_id", "variant", "event_type", "item_id", "value"]
             ).to_sql("events", con, if_exists="replace", index=False)
con.close()
print("Done. Sessions:", len(sessions), "| Events:", len(events))
