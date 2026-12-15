"""Noisy Lorenz-63 models: one with fixed parameters and one with Markov regime switching."""
import numpy as np


class L63Model:
    """
    Stochastic Lorenz-63 system with fixed parameters (Euler-Maruyama).
    """
    def __init__(self, sigma=10.0, beta=8/3, rho=28.0,
                 sigma_x=0.0, sigma_y=0.0, sigma_z=0.0):
        self.sigma = float(sigma)
        self.beta  = float(beta)
        self.rho   = float(rho)
        self.sigma_x = float(sigma_x)
        self.sigma_y = float(sigma_y)
        self.sigma_z = float(sigma_z)

    def forecast(self, N_gap, dt, x0):
        """
        N_gap : int
        dt    : float
        x0    : array-like, last dimension must be 3

        Returns
        -------
        traj : (N_gap+1, 3)
        """
        x = x0
        traj = np.zeros((N_gap + 1, 3), dtype=float)
        traj[0] = x
        for k in range(N_gap):
            X, Y, Z = x
            dx = self.sigma * (Y - X)
            dy = X * (self.rho - Z) - Y
            dz = X * Y - self.beta * Z
            drift = np.array([dx, dy, dz], dtype=float)
            noise = np.array([self.sigma_x, self.sigma_y, self.sigma_z], dtype=float) * np.sqrt(dt) * np.random.randn(3)
            x = x + drift * dt + noise
            traj[k + 1] = x
        return traj


class L63RegimeModel:
    def __init__(self, regimes, routing_matrix, holding_parameters,
                 sigma_x=0.0, sigma_y=0.0, sigma_z=0.0):
        """
        Stochastic Lorenz-63 system whose parameters switch between regimes. The regime index
        follows a continuous-time Markov chain with holding parameters h_r (exit rates) and a
        routing matrix (jump probabilities).
        """
        self.regimes = regimes
        self.routing_matrix = routing_matrix
        self.holding_parameters = holding_parameters
        self.n_regimes = len(regimes)
        self.sigma_x = sigma_x
        self.sigma_y = sigma_y
        self.sigma_z = sigma_z

    def forecast(self, Nt, dt, x0, y0, z0, S0):
        """
        Simulate a single trajectory with regime switching.
        """
        x = np.zeros(Nt+1)
        y = np.zeros(Nt+1)
        z = np.zeros(Nt+1)
        S = np.zeros(Nt+1, dtype=int)

        x[0], y[0], z[0], S[0] = x0, y0, z0, S0

        for n in range(1, Nt+1):
            current_regime = S[n - 1]
            holding_param = self.holding_parameters[current_regime]

            # Regime switching
            if np.random.rand() < holding_param * dt:
                S[n] = np.random.choice(self.n_regimes, p=self.routing_matrix[current_regime])
            else:
                S[n] = current_regime

            # Get regime parameters
            sigma, beta, rho = self._get_params(S[n])

            # Euler-Maruyama step with noise
            x[n] = x[n - 1] + sigma * (y[n - 1] - x[n - 1]) * dt + self.sigma_x * np.sqrt(dt) * np.random.randn()
            y[n] = y[n - 1] + (x[n - 1] * (rho - z[n - 1]) - y[n - 1]) * dt + self.sigma_y * np.sqrt(dt) * np.random.randn()
            z[n] = z[n - 1] + (x[n - 1] * y[n - 1] - beta * z[n - 1]) * dt + self.sigma_z * np.sqrt(dt) * np.random.randn()

        return x, y, z, S

    def ensemble_forecast(self, Nt, dt, x0, y0, z0, S0, ensemble_size):
        """
        Run an ensemble forecast of size `ensemble_size`.
        Returns arrays of shape (ensemble_size, N)
        """
        X = np.zeros((ensemble_size, Nt+1))
        Y = np.zeros((ensemble_size, Nt+1))
        Z = np.zeros((ensemble_size, Nt+1))
        S = np.zeros((ensemble_size, Nt+1), dtype=int)

        for i in range(ensemble_size):
            xi, yi, zi, Si = self.forecast(Nt, dt, x0[i], y0[i], z0[i], S0[i])
            X[i, :], Y[i, :], Z[i, :], S[i, :] = xi, yi, zi, Si

        return X, Y, Z, S

    def _get_params(self, regime_index):
        """
        Extract parameters for a given regime index.
        """
        regime = self.regimes[regime_index]
        return regime['sigma'], regime['beta'], regime['rho']
