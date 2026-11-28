"""STEP 2: The two 'brains' we will compare."""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def build_matrix(history, n_users, n_items):
    """Table: rows = users, columns = items, 1 if the user bought it."""
    m = np.zeros((n_users, n_items))
    m[history["user_id"].values, history["item_id"].values] = 1
    return m


def popular_items(history, n_items, k=10):
    """VARIANT A (traditional): the same top-k most bought items for everybody."""
    counts = history["item_id"].value_counts()
    return list(counts.index[:k])


def personalized_scores(matrix):
    """VARIANT B (AI): item-based collaborative filtering.
    Idea: items bought by the same people are 'similar'. Recommend items
    similar to what the user already bought."""
    item_sim = cosine_similarity(matrix.T)             # item x item similarity
    np.fill_diagonal(item_sim, 0)
    return matrix @ item_sim                           # score for each user/item


def recommend_for_user(uid, matrix, scores, popular, k=10):
    """AI recommendations. New users (no history) get popular items = cold start."""
    if matrix[uid].sum() == 0:
        return list(popular[:k])
    s = scores[uid].copy()
    s[matrix[uid] == 1] = -np.inf                      # don't re-recommend purchases
    return list(np.argsort(-s)[:k])
