"""
Test functions for the Mudchanatongsuk OU model in the Stochastic Control Approach module.
"""

import unittest
import os
import numpy as np
import pandas as pd

from arbitragelab.stochastic_control_approach.ou_model_mudchanatongsuk import OUModelMudchanatongsuk


class TestOUModelMudchanatongsuk(unittest.TestCase):
    """
    Tests the Mudchanatongsuk OU model in the Stochastic Control Approach module.
    """

    @classmethod
    def setUpClass(cls) -> None:
        """
        Setup data and params.
        """

        np.random.seed(0)

        project_path = os.path.dirname(__file__)

        path = project_path + '/test_data/gld_gdx_data.csv'
        data = pd.read_csv(path)
        data = data.set_index('Date')
        cls.dataframe = data[['GLD', 'GDX']]


    def test_fit(self):
        """
        Tests the fit method in the class.
        """

        # Creating an object of the class
        sc_mudchana = OUModelMudchanatongsuk()

        sc_mudchana.fit(self.dataframe)

        # Checking parameter values for spread calculation
        self.assertAlmostEqual(np.mean(sc_mudchana.spread), 2.0465361303, delta=1e-7)
        self.assertAlmostEqual(sc_mudchana.spread[7], 2.1073878043, delta=1e-7)
        self.assertAlmostEqual(sc_mudchana.spread[28], 2.0496029865, delta=1e-7)
        self.assertAlmostEqual(sc_mudchana.spread[-1], 2.0202245834, delta=1e-7)

        # Checking other parameter values.
        self.assertAlmostEqual(sc_mudchana.sigma, 0.503695, delta=1e-3)
        self.assertAlmostEqual(sc_mudchana.mu, 0.114877, delta=1e-3)
        self.assertAlmostEqual(sc_mudchana.k, 3.99205, delta=1e-3)
        self.assertAlmostEqual(sc_mudchana.theta, 1.98816, delta=1e-3)
        self.assertAlmostEqual(sc_mudchana.eta, 0.404292, delta=1e-3)
        self.assertAlmostEqual(sc_mudchana.rho, -0.97735, delta=1e-3)


    def test_describe(self):
        """
        Tests the describe method in the class.
        """

        # Creating an object of the class
        sc_mudchana = OUModelMudchanatongsuk()

        # Testing for the run fit before this method exception
        with self.assertRaises(Exception):
            sc_mudchana.describe()

        sc_mudchana.fit(self.dataframe)

        index = ['Ticker of first stock', 'Ticker of second stock',
                 'long-term mean of spread', 'rate of mean reversion of spread', 'standard deviation of spread', 'half-life of spread',
                 'Drift of stock B', 'standard deviation of stock B']

        data = ['GLD', 'GDX', 1.98816, 3.99205, 0.404292, 0.173632, 0.114877, 0.503695]

        # Testing the output of describe method
        pd.testing.assert_series_equal(pd.Series(index=index,data=data), sc_mudchana.describe(), check_exact=False, atol=1e-3)


    def test_optimal_weights(self):
        """
        Tests the optimal portfolio weights method in the class.
        """

        # Creating an object of the class
        sc_mudchana = OUModelMudchanatongsuk()

        # Testing for the run fit before this method exception
        with self.assertRaises(Exception):
            sc_mudchana.optimal_portfolio_weights(self.dataframe, gamma=-10)

        sc_mudchana.fit(self.dataframe)

        # Testing for invalid value of gamma exception
        with self.assertRaises(Exception):
            sc_mudchana.optimal_portfolio_weights(self.dataframe, gamma=10)

        weights = sc_mudchana.optimal_portfolio_weights(self.dataframe, gamma=-10)
        # Checking the values of weights
        self.assertAlmostEqual(np.mean(weights), -0.3184540762, delta=1e-3)
        self.assertAlmostEqual(weights[7], -0.6419277448, delta=1e-3)
        self.assertAlmostEqual(weights[28], -0.3400427823, delta=1e-3)
        self.assertAlmostEqual(weights[-1], -0.1363843416, delta=1e-3)


    def test_fit_known_correlation(self):
        """
        Tests that the fit method returns the correlation that the prices were simulated with.
        """

        # Parameters used for the simulation
        sigma, drift, k, theta, eta, delta_t = 0.25, 0.08, 5, 0.1, 0.15, 1 / 252
        decay = np.exp(-k * delta_t)
        spread_std = eta * np.sqrt((1 - decay ** 2) / (2 * k))

        for rho in (0.6, -0.6):
            # Exact covariance of the two daily moves, from the stochastic differential equations of the model
            covariance = rho * eta * sigma * (1 - decay) / k
            correlation = covariance / (spread_std * sigma * np.sqrt(delta_t))

            noise = np.random.default_rng(0).standard_normal((2016, 2))
            spread_noise = correlation * noise[:, 0] + np.sqrt(1 - correlation ** 2) * noise[:, 1]

            log_b = np.log(50) + np.cumsum((drift - 0.5 * sigma ** 2) * delta_t + sigma * np.sqrt(delta_t) * noise[:, 0])
            spread = np.full(len(noise), theta)
            for i in range(1, len(noise)):
                spread[i] = theta + (spread[i - 1] - theta) * decay + spread_std * spread_noise[i]

            prices = pd.DataFrame({'A': np.exp(log_b + spread), 'B': np.exp(log_b)})

            sc_mudchana = OUModelMudchanatongsuk()
            sc_mudchana.fit(prices)

            self.assertAlmostEqual(sc_mudchana.rho, rho, delta=0.05)


    def test_beta_solves_equation(self):
        """
        Tests that the alpha and beta functions solve the differential equation (22) in the paper.
        """

        sc_mudchana = OUModelMudchanatongsuk()
        sigma, k, theta, eta, rho, gamma = 0.25, 5, 0.1, 0.15, 0.6, -1
        sc_mudchana.sigma, sc_mudchana.k, sc_mudchana.theta = sigma, k, theta
        sc_mudchana.eta, sc_mudchana.rho, sc_mudchana.gamma = eta, rho, gamma

        step = 1e-5
        tau = np.array([0.05, 0.25, 0.5, 1])

        # pylint: disable=protected-access
        alpha_t, beta_t = sc_mudchana._alpha_beta_calc(tau)
        # Derivative with respect to t, which runs against the time remaining
        beta_slope = (sc_mudchana._alpha_beta_calc(tau - step)[1] - sc_mudchana._alpha_beta_calc(tau + step)[1]) / (2 * step)

        # Equation (22) is the coefficient of x in equation (20)
        residual = (gamma - 1) * eta ** 2 * beta_slope + (k * eta ** 2 - 2 * eta ** 4 * alpha_t) * beta_t \
                   - (gamma * eta ** 4 + 2 * gamma * rho * sigma * eta ** 3 + 2 * k * theta * eta ** 2) * alpha_t \
                   + gamma * k * (k * theta + 0.5 * eta ** 2 + rho * sigma * eta)

        np.testing.assert_allclose(residual, 0, atol=1e-6)


    def test_weights_after_split(self):
        """
        Tests that a share split, which only shifts the mean of the spread, leaves the optimal weights unchanged.
        """

        split = self.dataframe.copy()
        split['GDX'] = split['GDX'] / 10

        weights = []
        for prices, shift in ((self.dataframe, 0), (split, np.log(10))):
            sc_mudchana = OUModelMudchanatongsuk()
            sc_mudchana.fit(self.dataframe)
            sc_mudchana.theta += shift
            weights.append(sc_mudchana.optimal_portfolio_weights(prices, gamma=-10))

        np.testing.assert_allclose(weights[0], weights[1], atol=1e-8)
