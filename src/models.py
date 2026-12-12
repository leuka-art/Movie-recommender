import numpy as np
from surprise import BaselineOnly

def bias(data):
    return data[['rating']].mean()


def other_bias(data, type, lam=10):
    mu = data['rating'].mean()
    grouped_data = data.groupby(type)['rating'].agg(['sum', 'count'])
    bias = (grouped_data['sum'] - grouped_data['count'] * mu) / (grouped_data['count'] + lam)
    return mu, bias


def baseline_bias(optimiser, epochs, lambda_u, lambda_i):
    model = BaselineOnly(
        bsl_options={
            'method': 'als',
            'n_epochs': epochs,
            'reg_u': lambda_u,
            'reg_i': lambda_i}
            )
    return model
