import pandas as pd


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
