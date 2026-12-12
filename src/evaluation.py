import pandas as pd
import numpy as np
from collections import defaultdict


def recommend(algo, trainset, user_id, movies_df, n=10):
    user_idx = trainset.to_inner_uid(user_id)
    rated = {i for i, _ in trainset.ur[user_idx]}
    predictions = []
    for i in trainset.all_items():
        if i not in rated:
            movie_id = trainset.to_raw_iid(i)
            pred = algo.predict(user_id, movie_id).est
            predictions.append((movie_id, pred))
    predictions.sort(key=lambda x: x[1], reverse=True)
    recommendations = pd.DataFrame(predictions[:n], columns=["movieId", "predicted_rating"])
    return recommendations.merge(movies_df[["movieId", "title"]], on="movieId", how="left")


def similar_movie(algo, trainset, movie_id, movies_df, n=10):
    inner_id = trainset.to_inner_iid(movie_id)
    neighbors = algo.get_neighbors(inner_id, k=n)
    movie_ids = [trainset.to_raw_iid(i) for i in neighbors]
    return movies_df.set_index("movieId").loc[movie_ids][['title']]


def SVD_similar_movie(algo, trainset, movie_id, movies_df, n=10):
    inner_id = trainset.to_inner_iid(movie_id)
    target_vector = algo.qi[inner_id]
    item_vectors = algo.qi
    similarities = item_vectors @ target_vector
    similarities /= (np.linalg.norm(item_vectors, axis=1) * np.linalg.norm(target_vector))
    similarities[inner_id] -= np.inf
    nearest_inner_ids = np.argsort(similarities)[::-1][:n]
    movie_ids = [trainset.to_raw_iid(i) for i in nearest_inner_ids]
    return movies_df.set_index('movieId').loc[movie_ids, ['title']].assign(similarity=similarities[nearest_inner_ids])


def recommendation_metrics(predictions, k=10, threshold=4):

    def gain(r, threshold):
        return 2 ** (r - threshold + 1) - 1 if r >= threshold else 0

    user_ratings = defaultdict(list)
    for pred in predictions:
        user_ratings[pred.uid].append((pred.est, pred.r_ui))
    precisions = []
    recalls = []
    ndcgs = []
    for ratings in user_ratings.values():
        ratings.sort(key=lambda x: x[0], reverse=True)
        top_k = ratings[:k]
        relevant = sum(r >= threshold for _, r in ratings)
        hits = sum(r >= threshold for _, r in top_k)
        if relevant == 0:
            continue
        precisions.append(hits / k)
        recalls.append(hits / relevant)
        gains = [gain(r, threshold) for _, r in top_k]
        dcg = sum((2**gain - 1) / np.log2(i + 2) for i, gain in enumerate(gains))
        ideal_gains = sorted([gain(r, threshold) for _, r in ratings], reverse=True)[:k]
        idcg = sum((2**gain - 1) / np.log2(i + 2) for i, gain in enumerate(ideal_gains))
        ndcgs.append(dcg / idcg if idcg > 0 else 0)
    return {"Precision@K": np.mean(precisions), "Recall@K": np.mean(recalls), "NDCG@K": np.mean(ndcgs)}
