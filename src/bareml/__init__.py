"""Bare Metal ML: machine-learning algorithms built from first principles."""

from bareml.autograd import Value
from bareml.kmeans import KMeans
from bareml.knn import KNNClassifier
from bareml.linear import LinearRegression
from bareml.logistic import LogisticRegression
from bareml.metrics import accuracy, log_loss, mse, roc_auc
from bareml.nn import MLP, Layer, Module, Neuron, binary_cross_entropy, sgd_step

__all__ = [
    "KMeans",
    "KNNClassifier",
    "LinearRegression",
    "LogisticRegression",
    "MLP",
    "Layer",
    "Module",
    "Neuron",
    "Value",
    "accuracy",
    "binary_cross_entropy",
    "log_loss",
    "mse",
    "roc_auc",
    "sgd_step",
]
