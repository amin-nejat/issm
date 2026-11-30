# -*- coding: utf-8 -*-
"""
Created on Wed Jan 15 10:39:40 2020

@author: Amin
"""

import numpy as np
import utils

import jax
import jax.numpy as jnp
# %%
class RateModel:
    '''Abstract class for a rate network
    '''
    def __init__(self,pm,discrete=True,B=None):
        assert 'D' in pm.keys()

        self.pm = pm
        self.discrete = discrete
        self.B = np.eye(pm['D']) if B is None else np.array(B)

        if 't_eval' not in self.pm.keys(): self.pm['t_eval'] = None
    
    def rand_state(self, n_samples=1):
        """
        Random initial state.
        """
        return 0.01 * np.random.randn(n_samples, self.pm['D'])

    def generate_x_noise(self, x):
        """
        Generate Gaussian noise for the latent state.
        Subclasses can override this method to generate non-Gaussian noise.
        """
        noise = np.random.randn(*x.shape)
        return self.pm.get('x_noise', 0.0) * noise

    def generate_y_noise(self, y):
        """
        Generate Gaussian noise for the observations.
        Subclasses can override this method to generate non-Gaussian noise.
        """
        noise = np.random.randn(*y.shape)
        return self.pm.get('y_noise', 0.0) * noise

    def run(self, T, x0, u=None, dt=0.1, b=None):
        # Assume u is interventional input
        t = np.arange(0, T, dt)
        x = np.zeros((len(t), x0.shape[0], x0.shape[1]))
        
        if u is None:
            du = np.zeros(x0.shape)

        x[0, :, :] = x0
        for i in range(1, len(t)):
            external_input =b[:,i] if b is not None else None

            dx = dt * self.step(t[i], x[i-1], external_input)

            # Add noise to the latent state
            if self.pm.get('x_noise', 0.0) > 0:
                scale = 1 if self.discrete else np.sqrt(dt)
                dx += scale * self.generate_x_noise(x[i - 1])

            

            if u is not None:
                du = np.einsum('mn,km->kn', self.B, u[:, i])
                x[i] = (du == 0).astype(float) * (x[i-1] + dx) + du
            else:
                x[i] = x[i-1] + dx

        return t, x
    
    def _obs(self, x, t=None, u=None):
        """
        Internal observation model implementation.
        """
        if 'C_obs' in self.pm:
            y = x @ self.pm['C_obs'].T
        elif 'C' in self.pm:
            y = x @ self.pm['C'].T
        else:
            y = x.copy()
            
        nonlinearity = self.pm.get('obs_nonlinearity')
        if nonlinearity == 'tanh':
            y = np.tanh(y)
        elif nonlinearity == 'sin':
            y = np.sin(y)

        return y

    def obs(self, x, t=None, u=None):
        """Observation model: maps latent state to measurement."""
        y = self._obs(x, t, u)
        if self.pm.get('y_noise', 0.0) > 0:
            y += self.generate_y_noise(y)
        return y

    def flow(self, x, t=0.0):
        """Vector field f(x): returns dx/dt at state x (autonomous systems)."""
        return self.step(t, x)
    
    def linearize(self,x):
        t = np.array([0])
        step_ = lambda x: self.step(t,x[None,:])
        J = np.autograd.functional.jacobian(
            step_,x,create_graph=False,strict=False
        )
        return J
    
    def step(self,t,x,I=None):
        raise NotImplementedError

    
# %%
class Linear(RateModel):
    '''Linear Dynamical System
    '''
    def __init__(self,pm,discrete=True,B=None):
        keys = pm.keys()
        assert  'A' in keys
        super(Linear, self).__init__(pm,discrete=discrete,B=B)
        self.eye = np.eye(pm['D'])

    def step(self,t,x,I=None):
        dx = np.einsum('mn,bn->bm',-self.eye+self.pm['A'],x)
        
        return dx

# %%
class LowRankRNNModel(RateModel):
    def __init__(self, rnn, pm=None, discrete=True, B=None):
        if pm is None:
            pm = {}
        if 'D' not in pm:
            pm['D'] = rnn.hidden_dim
        super().__init__(pm, discrete=discrete, B=B)
        self.rnn = rnn.bind(rnn.params)

    def step(self, t, x, I=None):
        if I is None:
            ext_in = jnp.zeros_like(x)
        else:
            ext_in = self.rnn.W_in(jnp.array(I))
        new_x = jax.vmap(self.rnn.step)(jnp.array(x), ext_in)
        return np.array(new_x - x) / self.rnn.dt

    def _obs(self, x, t=None, u=None):
        y = self.rnn.obs(jnp.array(x))
        return np.array(y)


# %%
class Saddle(RateModel):
    def __init__(self,pm,discrete=False,B=None):
        '''simple saddle model
            cohs (list): list of the constant input drives (using -.1 and 0.1 as default)
            params (dict): dictionary of the parameters in the model (a,b,c) and system evolution
                (dt, euler timesep size), (ntrials, number of sample trials),
            time (int): number of 'units to run', time / dt is the number of steps
        '''
        keys = pm.keys()
        assert 'a' in keys and 'b' in keys and 'c' in keys
        assert 'coh' in keys
        super(Saddle, self).__init__(pm,discrete=discrete,B=B)

    def step(self,t,x,I=None):
        dx = np.stack([
            self.pm['a']*x[:,0]**3 +\
                self.pm['b']*x[:,0] + self.pm['coh'],
                self.pm['c']*x[:,1] + self.pm['coh']
            ],
        ).T

        return dx

# %%
class LineAttractor(Linear):
    def __init__(self,pm,discrete=False,B=None):
        keys = pm.keys()
        assert 'l0' in keys and 'r0' in keys and 'eval1' in keys

        l0 = pm['l0']
        l0 /= np.linalg.norm(l0)
        evals = np.diag([0,pm['eval1']])

        R = np.array([pm['r0'],l0])
        L = np.linalg.inv(R)
        A = R @ evals @ L
        theta = np.radians(45)
        c,s = np.cos(theta), np.sin(theta)
        Mrot = np.array(((c, -s), (s, c)))
        pm['A'] = Mrot @ A

        super(LineAttractor, self).__init__(pm,discrete=discrete,B=B)

        

# %%
class PointAttractor(Linear):
    def __init__(self,pm,discrete=False,B=None):
        keys = pm.keys()
        assert 'a1' in keys and 'a2' in keys
        # make sure they're negative
        assert pm['a1'] < 0 and pm['a2'] < 0
        pm['A'] = np.diag([-np.abs(pm['a1']),-np.abs(pm['a2'])]) 
        super(PointAttractor, self).__init__(pm,discrete=discrete,B=B)
    

# %%
class FFIntegrator(Linear):
    def __init__(self,pm,discrete=False,B=None):
        keys = pm.keys()
        pm['A'] = utils.ff_integrator_cnn(pm['D'])
        super(FFIntegrator, self).__init__(
            pm,discrete=discrete,B=B
        )

# %%
class LRIntegrator(Linear):
    def __init__(self,pm,discrete=False,B=None):
        keys = pm.keys()
        pm['A'] = utils.lr_integrator_cnn(pm['D'])
        super(LRIntegrator, self).__init__(
            pm,discrete=discrete,B=B
        )

# %%
class RotationalDynamics(RateModel):
    def __init__(self,pm,discrete=False,B=None):
        keys = pm.keys()

        super(RotationalDynamics, self).__init__(
            pm,discrete=discrete,B=B
        )

    def step(self,t,x,I=None):
        
        dx = np.stack([
            0*x[:,0],
            self.pm['a']*x[:,0]
            ],
        ).T

        return dx

    def obs(self, x, t=None, u=None):
        """Observation model: maps latent state to measurement."""
        x_ = np.stack((
            x[...,0] * np.cos(x[...,1]),
            x[...,0] * np.sin(x[...,1])
        ),axis=-1)

        y = self._obs(x_, t, u)
        if self.pm.get('y_noise', 0.0) > 0:
            y += self.generate_y_noise(y)
        return y

    # def obs(self,x,t=None,u=None):
    #     y = np.stack((
    #         x[...,0] * np.cos(x[...,1]),
    #         x[...,0] * np.sin(x[...,1])
    #     ),axis=-1)
    #     return y
    

    # def inv_obs(self,y,t=None,u=None):
    #     x = np.stack((
    #         np.sqrt(y[...,0]**2 + y[...,1]**2),
    #         np.arctan2(y[...,1], y[...,0])
    #     ),axis=-1)
    #     return x

# %%
class DynamicAttractor(RateModel):
    def __init__(self,pm,discrete=False,B=None):
        keys = pm.keys()
        assert 'a1' in keys and 'a2' in keys
        super(DynamicAttractor, self).__init__(
            pm,discrete=discrete,B=B
        )
    def step(self,t,x,I=None):
        
        dx = np.stack([
            self.pm['a1']*x[:,0],
            self.pm['a2']*(1-x[:,0])
            ],
        ).T

        return dx
    

    def obs(self, x, t=None, u=None):
        """Observation model: maps latent state to measurement."""
        x_ = np.stack((
            (1-x[...,0]) * np.cos(x[...,1]),
            (1-x[...,0]) * np.sin(x[...,1])
        ),axis=-1)

        y = self._obs(x_, t, u)
        if self.pm.get('y_noise', 0.0) > 0:
            y += self.generate_y_noise(y)
        return y

    # def obs(self,x,t=None,u=None):
    #     y = np.stack((
    #         (1-x[...,0]) * np.cos(x[...,1]),
    #         (1-x[...,0]) * np.sin(x[...,1])
    #     ),axis=-1)
    #     return y

    # def inv_obs(self,y,t=None,u=None):
    #     x = np.stack((
    #         1-np.sqrt(y[...,0]**2 + y[...,1]**2),
    #         np.arctan2(y[...,1], y[...,0])
    #     ),axis=-1)
    #     return x

# %%
class VanDerPol(RateModel):
    """
    Van der Pol oscillator:
        dx/dt = y
        dy/dt = mu * (1 - x^2) * y - x
    """
    def __init__(self,pm,discrete=False,B=None):
        keys = pm.keys()
        assert 'mu' in keys
        super(VanDerPol, self).__init__(
            pm,discrete=discrete,B=B
        )

    def step(self,t,x,I=None):
        dx = np.stack([
            x[:, 1],
            self.pm['mu'] * (1 - x[:, 0]**2) * x[:, 1] - x[:, 0]
            ],
        ).T

        return dx


# %%
class HopfNormalForm(RateModel):
    """
    Supercritical Hopf normal form in Cartesian coordinates:
        dx1/dt = mu*x1 - omega*x2 - (x1^2 + x2^2)*x1
        dx2/dt = omega*x1 + mu*x2 - (x1^2 + x2^2)*x2
    """
    def __init__(self,pm,discrete=False,B=None):
        keys = pm.keys()
        assert 'mu' in keys and 'omega' in keys
        super(HopfNormalForm, self).__init__(
            pm,discrete=discrete,B=B
        )

    def step(self,t,x,I=None):
        r2 = x[:, 0]**2 + x[:, 1]**2
        dx = np.stack([
            self.pm['mu'] * x[:, 0] - self.pm['omega'] * x[:, 1] - r2 * x[:, 0],
            self.pm['omega'] * x[:, 0] + self.pm['mu'] * x[:, 1] - r2 * x[:, 1]
            ],
        ).T

        return dx


# %%
class FitzHughNagumo(RateModel):
    """
    FitzHugh-Nagumo model — a 2D reduction of Hodgkin-Huxley neuron dynamics:
        dv/dt = v - v^3/3 - w + I_ext
        dw/dt = (v + a - b*w) / tau
    """
    def __init__(self,pm,discrete=False,B=None):
        keys = pm.keys()
        assert  'a' in keys and 'b' in keys and 'tau' in keys and 'I_ext' in keys
        super(FitzHughNagumo, self).__init__(
            pm,discrete=discrete,B=B
        )

    def step(self,t,x,I=None):
        v, w = x[:, 0], x[:, 1]
        dx = np.stack([
            v - (v**3) / 3.0 - w + self.pm['I_ext'],
            (v + self.pm['a'] - self.pm['b'] * w) / self.pm['tau']
            ],
        ).T
        
        return dx
