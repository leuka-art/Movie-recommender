from surprise import BaselineOnly


def baseline_bias(optimiser, epochs, lambda_u, lambda_i):
    model = BaselineOnly(
        bsl_options={
            'method': 'als',
            'n_epochs': epochs,
            'reg_u': lambda_u,
            'reg_i': lambda_i}
            )
    return model
