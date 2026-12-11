from surprise import Dataset, Reader

def data_processing(dataset, scale):
    reader = Reader(rating_scale=scale)
    data = Dataset.load_from_df(dataset, reader)
    return data