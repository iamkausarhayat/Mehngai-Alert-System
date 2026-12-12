"""
nn_module.py  (Student C: Neural network model)

What this file does:
    1. Builds Student C's models: a small neural network and a bigger neural network.
    2. Trains and tests them in exactly the same way as Student B's models
       (same features, same time-based split, same MAE, RMSE and R2),
       so that the two students' models can be compared fairly.

Neural network used: MLPRegressor from scikit-learn (a "multi-layer perceptron").
    - It has an input layer, one or more hidden layers and one output.
    - Every hidden layer has "neurons". The numbers in hidden_layer_sizes tell
      how many neurons each hidden layer has: (16,) = one layer of 16 neurons,
      (64, 32) = a layer of 64 neurons and then a layer of 32 neurons.
    - A bigger network can learn more complicated patterns, but it can also
      learn the noise of the training data (overfitting).

Two scalers are used:
    - StandardScaler on the features (X): networks learn badly with big numbers.
    - StandardScaler on the target (y) with TransformedTargetRegressor: our target
      is a small number like 0.02 (= 2% change). Scaling it helps the network.
      The prediction is turned back to the normal % change automatically.

Other files use this like this:
    from src.nn_module import get_nn_models, evaluate_nn
"""

from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.model_module import evaluate_models

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
SMALL = (16,)          # one hidden layer with 16 neurons
LARGE = (64, 32)       # two hidden layers: 64 and 32 neurons
MAX_ITER = 2000        # maximum number of training rounds (epochs)
RANDOM_STATE = 42      # makes the network give the same answer every time

NN_SMALL = "Neural Network (16)"
NN_LARGE = "Neural Network (64,32)"


def make_network(hidden_layers):
    """One neural network: scale X -> network that learns the scaled target."""
    net = MLPRegressor(hidden_layer_sizes=hidden_layers, max_iter=MAX_ITER,
                       random_state=RANDOM_STATE)
    return make_pipeline(
        StandardScaler(),
        TransformedTargetRegressor(regressor=net, transformer=StandardScaler()),
    )


def get_nn_models():
    """Student C's two settings (small network and bigger network)."""
    return {
        NN_SMALL: make_network(SMALL),
        NN_LARGE: make_network(LARGE),
    }


def evaluate_nn(df, item):
    """
    Train and test only the neural networks for one item.
    Returns the same three things as evaluate_models in model_module.py:
        results (MAE, RMSE, R2 for each network), preds, test rows.
    """
    return evaluate_models(df, item, models=get_nn_models())


# ---------------------------------------------------------------
# Quick test: run this file directly
#     py -m src.nn_module
# ---------------------------------------------------------------
if __name__ == "__main__":
    from src.data_module import load_data, clean_data, ITEMS

    data, _ = clean_data(load_data())
    for name in ITEMS:
        res, _, test_part = evaluate_nn(data, name)
        print(f"\n=== {name} (test months: {test_part['month'].min():%b %Y} to "
              f"{test_part['month'].max():%b %Y}) ===")
        print(res.to_string(index=False))
