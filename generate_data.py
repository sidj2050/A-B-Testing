"""STEP 1: Create fake (simulated) shop data: items, users, purchase history."""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)          # fixed seed = same results every run
os.makedirs("data", exist_ok=True)

N_USERS, N_ITEMS, N_CATS = 10000, 200, 8

# ---------- ITEMS ----------
item_cat = rng.integers(0, N_CATS, N_ITEMS)            # category of each item
price = rng.integers(10, 200, N_ITEMS)                 # price in dollars
pop_raw = rng.pareto(1.5, N_ITEMS) + 1                 # few items very popular
popularity = pop_raw / pop_raw.sum()
items = pd.DataFrame({"item_id": range(N_ITEMS), "category": item_cat,
                      "price": price, "popularity": popularity})

# ---------- USERS ----------
user_type = rng.choice(["new", "returning"], N_USERS, p=[0.35, 0.65])
device = rng.choice(["mobile", "desktop"], N_USERS, p=[0.6, 0.4])
fav1 = rng.integers(0, N_CATS, N_USERS)                # hidden taste #1
fav2 = (fav1 + rng.integers(1, N_CATS, N_USERS)) % N_CATS  # hidden taste #2
users = pd.DataFrame({"user_id": range(N_USERS), "user_type": user_type,
                      "device": device, "fav1": fav1, "fav2": fav2})

# ---------- PURCHASE HISTORY (only returning users have any) ----------
rows = []
for uid in range(N_USERS):
    if user_type[uid] == "returning":
        n = rng.integers(5, 21)                        # 5 to 20 past purchases
        liked = (item_cat == fav1[uid]) | (item_cat == fav2[uid])
        w = np.where(liked, 10.0, 1.0) * (popularity ** 0.4)
        w = w / w.sum()
        bought = rng.choice(N_ITEMS, n, replace=False, p=w)
        rows += [(uid, int(i)) for i in bought]
history = pd.DataFrame(rows, columns=["user_id", "item_id"])

items.to_csv("data/items.csv", index=False)
users.to_csv("data/users.csv", index=False)
history.to_csv("data/history.csv", index=False)
print("Items:", len(items), "| Users:", len(users), "| History rows:", len(history))
print(users["user_type"].value_counts())
