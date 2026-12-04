"""逐段搜索所用的协方差自适应进化策略。"""

import numpy as np


class CMA:
    """正权重全协方差 CMA-ES，阶段内更新均值、协方差与全局步长。"""

    def __init__(self, dimension, population, seed):
        self.rng = np.random.default_rng(seed)
        self.population = population
        self.mean = np.zeros(dimension)
        self.covariance = np.eye(dimension)
        self.path_cov = np.zeros(dimension)
        self.path_sigma = np.zeros(dimension)
        self.sigma = 0.6
        self.generation = 0

        self.weights = np.log(population / 2 + 0.5) - np.log(np.arange(1, population // 2 + 1))
        self.weights /= self.weights.sum()
        mu = 1 / (self.weights @ self.weights)
        n = dimension
        self.mu = mu
        self.cs = (mu + 2) / (n + mu + 5)
        self.ds = 1 + 2 * max(0, np.sqrt((mu - 1) / (n + 1)) - 1) + self.cs
        self.cc = (4 + mu / n) / (n + 4 + 2 * mu / n)
        self.c1 = 2 / ((n + 1.3) ** 2 + mu)
        self.cmu = min(1 - self.c1, 2 * (mu - 2 + 1 / mu) / ((n + 2) ** 2 + mu))
        self.chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))

    def ask(self):
        eigenvalues, vectors = np.linalg.eigh(self.covariance)
        scales = np.sqrt(np.maximum(eigenvalues, 1e-12))
        self.inverse_root = (vectors / scales) @ vectors.T
        normal = self.rng.standard_normal((self.population, len(self.mean)))
        return self.mean + self.sigma * (normal * scales) @ vectors.T

    def tell(self, candidates, scores):
        selected = np.argsort(scores, kind="stable")[:len(self.weights)]
        steps = (candidates[selected] - self.mean) / self.sigma
        shift = self.weights @ steps
        self.mean += self.sigma * shift
        self.path_sigma = (1 - self.cs) * self.path_sigma + (
            np.sqrt(self.cs * (2 - self.cs) * self.mu) * (self.inverse_root @ shift)
        )
        self.generation += 1
        norm = np.linalg.norm(self.path_sigma)
        scaled = norm / np.sqrt(1 - (1 - self.cs) ** (2 * self.generation))
        active = scaled < (1.4 + 2 / (len(shift) + 1)) * self.chi
        self.path_cov = (1 - self.cc) * self.path_cov + (
            active * np.sqrt(self.cc * (2 - self.cc) * self.mu) * shift
        )
        correction = (not active) * self.cc * (2 - self.cc)
        self.covariance = (
            (1 - self.c1 - self.cmu + self.c1 * correction) * self.covariance
            + self.c1 * np.outer(self.path_cov, self.path_cov)
            + self.cmu * (steps.T * self.weights) @ steps
        )
        self.sigma *= np.exp(self.cs / self.ds * (norm / self.chi - 1))
