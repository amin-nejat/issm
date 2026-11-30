# -*- coding: utf-8 -*-
"""
@author: Amin
"""

import jax.random as jxr
import jax.numpy as jnp
import numpyro.distributions as dist

from jax.example_libraries import optimizers
from jax import jit, value_and_grad, vmap

from tqdm.auto import trange
import flax.linen as nn
import jax

from models import fLDS
from params import ParamsVariationalLSTM, ParamsStructuredVariationalTransformer
from jaxtyping import Array, Float

# %%
class VariationalLSTM:
    def __init__(self,shape,interventional: bool):
        self.shape = shape
        self.f_mu = [nn.softmax]
        self.f_scale = [nn.softmax]
        self.interventional = interventional
    
    def init(self, key: jxr.PRNGKey, fs, shape):
        vars = []

        for i in range(len(fs)):
            if not hasattr(fs[i],'init'):
                continue
            k1, key = jxr.split(key,2)
            vars.append(fs[i].init(k1, jnp.ones(shape[i])))

        return tuple(vars)

    def _apply(self, params: ParamsVariationalLSTM, fs, y):
        for i in range(len(fs)):
            if hasattr(fs[i],'apply'):
                y = fs[i].apply(params[i],y)
            else:
                y = fs[i](y) 
        return y

    
    def __call__(
            self, 
            params: ParamsVariationalLSTM, 
            key: jxr.PRNGKey, 
            y: Float[Array, "num_timesteps emission_dim"],
            u: Float[Array, "num_timesteps stim_dim"]
        ):
        data = jnp.hstack((y,u))[None]

        mu = self._apply(params.theta_mu,self.f_mu,data).reshape(self.shape)
        sg = self._apply(params.theta_scale,self.f_scale,data).reshape(self.shape)

        Bu = jnp.einsum('tn,dn->td',u,params.B)
        if self.interventional:
            mu = (Bu==0).astype(float)*(mu)+Bu
        else:
            mu = mu+Bu

        sample = dist.Normal(mu,sg).sample(key)
        lp = dist.Normal(mu,sg).log_prob(sample)

        return sample[0],lp
    
    def posterior_mean(
            self, 
            params: ParamsVariationalLSTM, 
            y: Float[Array, "num_timesteps emission_dim"],
            u: Float[Array, "num_timesteps stim_dim"]
        ):
        data = jnp.hstack((y,u))[None]
        mu = self._apply(params.theta_mu,self.f_mu,data).reshape(self.shape)

        Bu = jnp.einsum('tn,dn->td',u,params.B)
        if self.interventional:
            mu = (Bu==0).astype(float)*(mu)+Bu
        else:
            mu = mu+Bu
        
        return mu[0]
    
    def posterior_scale(
            self, 
            params: ParamsVariationalLSTM,             
            y: Float[Array, "num_timesteps emission_dim"],
            u: Float[Array, "num_timesteps stim_dim"]
        ):
        data = jnp.hstack((y,u))[None]
        scale = self._apply(params.theta_scale,self.f_scale,data).reshape(self.shape)
        return scale[0]

# %%
class AmortizedLSTM(VariationalLSTM):
    """Differentiable representation of RNN for inference"""
    
    def __init__(self, D: int, N: int, M: int, key: jxr.PRNGKey, interventional: bool, H: int = 10, T: int = 10):
        '''initialize an instance
        '''        
        super(AmortizedLSTM, self).__init__(shape=(1,T,D),interventional=interventional)
        
        self.f_mu = [
            nn.RNN(nn.LSTMCell(H)),
            nn.Dense(D)
        ]

        self.f_scale = [
            nn.RNN(nn.LSTMCell(H)),
            nn.Dense(D),
            lambda x: nn.softplus(x)
        ]

        k1, key = jxr.split(key,2)
        theta_mu = self.init(k1,self.f_mu,[(1,T,M+N),(1,T,H)])

        k1, key = jxr.split(k1,2)
        theta_scale = self.init(key,self.f_scale,[(1,T,M+N),(1,T,H)])

        self.params = ParamsVariationalLSTM(
            theta_mu = theta_mu,
            theta_scale = theta_scale,
            B=jnp.zeros((D,M))
        )

# %%
class TransformerEncoder(nn.Module):
    num_layers: int
    num_heads: int
    qkv_features: int
    mlp_dim: int

    @nn.compact
    def __call__(self, x):
        # Convolutional Positional Embedding (Depthwise 1D Conv)
        pos_emb = nn.Conv(
            features=x.shape[-1],
            kernel_size=(3,),
            feature_group_count=x.shape[-1],
            padding='SAME'
        )(x)
        x = x + nn.gelu(pos_emb)
        for _ in range(self.num_layers):
            y = nn.LayerNorm()(x)
            y = nn.SelfAttention(num_heads=self.num_heads, qkv_features=self.qkv_features)(y)
            x = x + y
            y = nn.LayerNorm()(x)
            y = nn.Dense(self.mlp_dim)(y)
            y = nn.gelu(y)
            y = nn.Dense(x.shape[-1])(y)
            x = x + y
        return x

class AmortizedTransformer(VariationalLSTM):
    """Differentiable representation of Transformer for inference"""
    
    def __init__(self, D: int, N: int, M: int, key: jxr.PRNGKey, interventional: bool, H: int = 64, num_heads: int = 4, num_layers: int = 2, T: int = 10):
        super(AmortizedTransformer, self).__init__(shape=(1,T,D), interventional=interventional)
        
        self.f_mu = [
            nn.Dense(H),
            TransformerEncoder(num_layers=num_layers, num_heads=num_heads, qkv_features=H//num_heads, mlp_dim=H*2),
            nn.Dense(D)
        ]

        self.f_scale = [
            nn.Dense(H),
            TransformerEncoder(num_layers=num_layers, num_heads=num_heads, qkv_features=H//num_heads, mlp_dim=H*2),
            nn.Dense(D),
            lambda x: nn.softplus(x)
        ]

        k1, key = jxr.split(key, 2)
        theta_mu = self.init(k1, self.f_mu, [(1, T, M+N), (1, T, H), (1, T, H)])

        k1, key = jxr.split(key, 2)
        theta_scale = self.init(k1, self.f_scale, [(1, T, M+N), (1, T, H), (1, T, H)])

        self.params = ParamsVariationalLSTM(
            theta_mu=theta_mu,
            theta_scale=theta_scale,
            B=jnp.zeros((D, M))
        )


# %%
class StructuredAmortizedTransformer(VariationalLSTM):
    """
    A structured variational posterior that uses a Transformer to parameterize
    a time-varying Linear Dynamical System (LDS). This models temporal correlations
    in the posterior, q(x | y, u), avoiding the issues of mean-field posteriors.
    """
    def __init__(self, D: int, N: int, M: int, key: jxr.PRNGKey, interventional: bool, H: int = 64, num_heads: int = 4, num_layers: int = 2, T: int = 10):
        super(StructuredAmortizedTransformer, self).__init__(shape=(1, T, D), interventional=interventional)
        
        # Define network architectures
        self.f_base = [
            nn.Dense(H),
            TransformerEncoder(num_layers=num_layers, num_heads=num_heads, qkv_features=H//num_heads, mlp_dim=H*2),
        ]
        # Initialize A to identity, b to zero, mu to zero, scales to small positive constants
        # This prevents exponential explosion of latent states at initialization.
        self.f_A = [nn.Dense(D*D, kernel_init=jax.nn.initializers.zeros, bias_init=lambda k, s, d: jnp.eye(D, dtype=d).flatten())]
        self.f_b = [nn.Dense(D, kernel_init=jax.nn.initializers.zeros)]
        self.f_Q = [nn.Dense(D, kernel_init=jax.nn.initializers.zeros, bias_init=jax.nn.initializers.constant(-2.0)), lambda x: nn.softplus(x) + 1e-4] 
        self.f_x0_mu = [nn.Dense(D, kernel_init=jax.nn.initializers.zeros)]
        self.f_x0_log_diag_Q = [nn.Dense(D, kernel_init=jax.nn.initializers.zeros, bias_init=jax.nn.initializers.constant(-2.0))]

        # Initialize parameters
        k_base, k_A, k_b, k_Q, k_x0_mu, k_x0_log_diag_Q, key = jxr.split(key, 7)

        # Input shapes for initialization
        base_in_shape = [(1, T, M+N), (1, T, H)]
        head_in_shape = [(1, T, H)]
        h0_in_shape = [(1, H)]

        theta_base = self.init(k_base, self.f_base, base_in_shape)
        theta_A = self.init(k_A, self.f_A, head_in_shape)
        theta_b = self.init(k_b, self.f_b, head_in_shape)
        theta_Q = self.init(k_Q, self.f_Q, head_in_shape)
        
        theta_x0_mu = self.init(k_x0_mu, self.f_x0_mu, h0_in_shape)
        theta_x0_log_diag_Q = self.init(k_x0_log_diag_Q, self.f_x0_log_diag_Q, h0_in_shape)

        self.params = ParamsStructuredVariationalTransformer(
            theta_base=theta_base,
            theta_A=theta_A,
            theta_b=theta_b,
            theta_Q=theta_Q,
            theta_x0_mu=theta_x0_mu,
            theta_x0_log_diag_Q=theta_x0_log_diag_Q,
            B=jnp.zeros((D, M))
        )

    def get_posterior_params(self, params: ParamsStructuredVariationalTransformer, y, u):
        """
        Runs the recognition network to get the parameters of the time-varying
        LDS posterior.
        """
        data = jnp.hstack((y,u))[None] # Add batch dim
        
        # Run base transformer
        h = self._apply(params.theta_base, self.f_base, data) # (1, T, H)
        
        # Get time-varying posterior LDS parameters from heads
        D = self.shape[-1]
        A_flat = self._apply(params.theta_A, self.f_A, h)
        A = A_flat.reshape(h.shape[1], D, D) # (T, D, D)
        
        b = self._apply(params.theta_b, self.f_b, h)[0] # (T, D)
        
        scale = self._apply(params.theta_Q, self.f_Q, h)[0] # (T, D)
        
        # For initial state, take features from the first time step
        h0 = h[:, 0, :] # (1, H)
        x0_mu = self._apply(params.theta_x0_mu, self.f_x0_mu, h0)[0] # (D,)
        x0_log_scale = self._apply(params.theta_x0_log_diag_Q, self.f_x0_log_diag_Q, h0)[0] # (D,)
        x0_scale = jnp.exp(x0_log_scale)
        
        return A, b, scale, x0_mu, x0_scale

    def __call__(self, params: ParamsStructuredVariationalTransformer, key: jxr.PRNGKey, y, u):
        """
        Samples from the structured posterior q(x|y,u) and computes its log probability.
        """
        A, b, scale, x0_mu, x0_scale = self.get_posterior_params(params, y, u)
        T, D = y.shape[0], self.shape[-1]

        k0, key = jxr.split(key)
        
        # Sample initial state and get its log prob
        x0_dist = dist.Normal(x0_mu, x0_scale)
        x0_sample = x0_dist.sample(k0)
        lp0 = x0_dist.log_prob(x0_sample)
        
        # Define the scan function for sampling and log prob
        def sample_step(carry, t):
            x_prev, key_t = carry
            k_t, key_next = jxr.split(key_t)
            
            # Transition is from t-1 to t. For x_t, we use params at t-1.
            mu_t = A[t-1] @ x_prev + b[t-1]
            scale_t = scale[t-1]
            
            x_t_dist = dist.Normal(mu_t, scale_t)
            x_t = x_t_dist.sample(k_t)
            lp_t = x_t_dist.log_prob(x_t)
            
            return (x_t, key_next), (x_t, lp_t)

        # Run the scan over time steps 1 to T
        initial_carry = (x0_sample, key)
        _, (x_samples_scan, lp_scan) = jax.lax.scan(
            sample_step, initial_carry, jnp.arange(1, T)
        )
        
        # Combine initial state with the rest of the samples
        x_sample = jnp.vstack([x0_sample[None, :], x_samples_scan])
        log_prob = jnp.vstack([lp0[None, :], lp_scan])

        return x_sample, log_prob

    def posterior_mean(self, params: ParamsStructuredVariationalTransformer, y, u):
        """
        Computes the mean of the posterior distribution E[x_t] by running a
        forward filter.
        """
        A, b, scale, x0_mu, x0_scale = self.get_posterior_params(params, y, u)
        T, D = y.shape[0], self.shape[-1]
        
        def filter_step(mu_prev, t):
            mu_t = A[t-1] @ mu_prev + b[t-1]
            return mu_t, mu_t
            
        _, mu_scan = jax.lax.scan(filter_step, x0_mu, jnp.arange(1, T))
        
        posterior_mean_traj = jnp.vstack([x0_mu[None, :], mu_scan])
        
        return posterior_mean_traj


# %%
def infer(
        key: jxr.PRNGKey,
        joint: fLDS,
        recognition: VariationalLSTM,
        y: Float[Array, "num_batches num_timesteps emission_dim"],
        u: Float[Array, "num_batches num_timesteps stim_dim"],
        n_iter: int = 100,
        step_size: float = .1,
        b1: float = .8,
        b2: float = .9,
        gamma: float = 1.
    ):
    opt_init, opt_update, get_params = optimizers.adam(step_size,b1=b1,b2=b2)
    opt_state = opt_init((recognition.params, joint.params))

    # TODO: Fix batch size and log prior
    batch_size = len(y)
    
    def batch_elbo(params,key,y,u):
        def elbo(params,key,y,u):
            (recognition_params, joint_params) = params

            k1, key = jxr.split(key,2)
            # variational sample and log prob

            if joint_params.dynamics.B is None:
                recognition_params = recognition_params._replace(B=joint.dynamics.B)
            else:
                recognition_params = recognition_params._replace(B=joint_params.dynamics.B)
            x,lp = recognition(recognition_params,k1,y,u)
            log_prior = lp.sum()

            # Compute joint log probability over many samples of
            log_joint = joint.log_prob(joint_params,y,u,x)

            # ELBO is the expected joint log probability plus entropy
            return  -log_joint+gamma*log_prior, log_joint, log_prior

        fun = vmap(
            lambda y,u: elbo(params,key,y,u),
            in_axes=(0,0),
            out_axes=0
        )
        val = fun(y,u)
        elbo_loss, log_joint, log_prior = jnp.array(val).mean(1)
        
        return elbo_loss, (log_joint, log_prior)
    
    @jit
    def update(params,key,y,u,i,opt_state):
        ''' Perform a forward pass, calculate the MSE & perform a SGD step. '''

        (loss, (log_joint, log_prior)), grads = value_and_grad(
                batch_elbo,has_aux=True,allow_int=True
            )(params,key,y,u)
        
        opt_state = opt_update(i, grads, opt_state)
        params = get_params(opt_state)
        
        return loss, log_joint, log_prior, opt_state, params


    params = get_params(opt_state)

    pbar = trange(n_iter)
    pbar.set_description('jit compiling ...')

    losses = []

    for i in pbar:
        key, k1 = jxr.split(key,2)
        loss,log_joint,log_prior,opt_state,params = \
            update(params,k1,y,u,i,opt_state)
        
        losses.append(loss)
        if i % 10 == 0:
            pbar.set_description(
                'ELBO: {:.2f}, Log Joint: {:.2f}, Log Prior: {:.2f}'.format(loss, log_joint, log_prior)
            )

    
    (recognition_params, joint_params) = params

    if joint_params.dynamics.B is None:
        recognition_params = recognition_params._replace(B=joint.dynamics.B)
    else:
        recognition_params = recognition_params._replace(B=joint_params.dynamics.B)
    
    recognition.params = recognition_params
    joint.set_params(joint_params)
    
    return losses


# %%
def infer_history(
        key: jxr.PRNGKey,
        joint,
        y: Float[Array, "num_batches num_timesteps_plus_one emission_dim"],
        u: Float[Array, "num_batches num_timesteps stim_dim"],
        n_iter: int = 100,
        step_size: float = .1,
        b1: float = .8,
        b2: float = .9,
    ):
    """Fit a history-response model with a variational latent representation.

    The encoder parameterizes the posterior mean of ``q(z_t | history_t)``
    and a shared diagonal scale is learned across time. The response and
    likelihood define ``p(y_{t+1} | z_t, u_t)``, with a standard normal prior
    on each ``z_t``.
    """
    num_trials, num_steps = y.shape[0], u.shape[1]
    log_scale = jnp.zeros(joint.encoder.representation_dim)
    params = (joint.encoder.params, joint.response.params, log_scale)
    opt_init, opt_update, get_params = optimizers.adam(
        step_size, b1=b1, b2=b2
    )
    opt_state = opt_init(params)

    def trajectory_elbo(params, y_trial, u_trial, trial_key):
        encoder_params, response_params, log_scale = params
        z_scale = jnp.exp(log_scale)
        initial_history = (
            jnp.zeros(
                (joint.encoder.max_history, joint.encoder.N),
                dtype=y_trial.dtype,
            ).at[0].set(y_trial[0]),
            jnp.zeros(
                (joint.encoder.max_history, joint.encoder.M),
                dtype=u_trial.dtype,
            ),
            0,
        )
        step_keys = jxr.split(trial_key, num_steps)

        def step(carry, values):
            y_history, u_history, time_index = carry
            intervention, y_next, sample_key = values
            z_mean = joint.encoder.encode_padded(
                encoder_params, y_history, u_history
            )
            z = z_mean + z_scale * jxr.normal(sample_key, z_mean.shape)
            mean = joint.response(response_params, z, intervention)
            log_likelihood = joint.likelihood.log_prob(
                joint.likelihood.params, mean, y=y_next
            )
            kl = 0.5 * jnp.sum(
                z_scale ** 2 + z_mean ** 2 - 1.0 - 2.0 * log_scale
            )
            y_history = y_history.at[time_index + 1].set(y_next)
            u_history = u_history.at[time_index].set(intervention)
            return (
                y_history,
                u_history,
                time_index + 1,
            ), log_likelihood - kl

        _, elbo_terms = jax.lax.scan(
            step,
            initial_history,
            (u_trial, y_trial[1:], step_keys),
        )
        return elbo_terms.sum()

    def loss(params, key):
        trial_keys = jxr.split(key, num_trials)
        elbos = vmap(
            lambda y_trial, u_trial, trial_key: trajectory_elbo(
                params, y_trial, u_trial, trial_key
            ),
            in_axes=(0, 0, 0),
        )(y, u, trial_keys)
        return -elbos.mean()

    @jit
    def update(params, key, iteration, opt_state):
        loss_value, gradients = value_and_grad(loss)(params, key)
        opt_state = opt_update(iteration, gradients, opt_state)
        return loss_value, opt_state, get_params(opt_state)

    params = get_params(opt_state)
    pbar = trange(n_iter)
    pbar.set_description('jit compiling ...')
    losses = []

    for iteration in pbar:
        key, fit_key = jxr.split(key)
        loss_value, opt_state, params = update(
            params, fit_key, iteration, opt_state
        )
        losses.append(loss_value)
        if iteration % 10 == 0:
            pbar.set_description('Negative ELBO: {:.2f}'.format(loss_value))

    joint.encoder.params, joint.response.params, variational_log_scale = params
    joint.params = (
        joint.encoder.params,
        joint.response.params,
        joint.likelihood.params,
    )
    return losses, variational_log_scale


def history_conditional_means(joint, y, u):
    """Compute teacher-forced conditional means from a fitted history model."""
    encoder_params, response_params, _ = joint.params

    def trajectory_means(y_trial, u_trial):
        initial_history = (
            jnp.zeros(
                (joint.encoder.max_history, joint.encoder.N),
                dtype=y_trial.dtype,
            ).at[0].set(y_trial[0]),
            jnp.zeros(
                (joint.encoder.max_history, joint.encoder.M),
                dtype=u_trial.dtype,
            ),
            0,
        )

        def step(carry, values):
            y_history, u_history, time_index = carry
            intervention, y_next = values
            z = joint.encoder.encode_padded(
                encoder_params, y_history, u_history
            )
            mean = joint.response(response_params, z, intervention)
            y_history = y_history.at[time_index + 1].set(y_next)
            u_history = u_history.at[time_index].set(intervention)
            return (
                y_history,
                u_history,
                time_index + 1,
            ), mean

        _, means = jax.lax.scan(step, initial_history, (u_trial, y_trial[1:]))
        return means

    return vmap(trajectory_means, in_axes=(0, 0))(y, u)


# %%
def solve_lds(
        key: jxr.PRNGKey,
        joint: fLDS,
        recognition: VariationalLSTM,
        y: Float[Array, "num_batches num_timesteps emission_dim"],
        u: Float[Array, "num_batches num_timesteps stim_dim"],
        n_iter: int = 100,
        step_size: float = .1,
    ):

    opt_init, opt_update, get_params = optimizers.adam(step_size,b1=.8,b2=.9)
    opt_state = opt_init(joint.dynamics.params)
    
    params = get_params(opt_state)    
    

    def batch_ll(params,key,y,u):
        def ll(params,key,y,u):
            k1, key = jxr.split(key,2)
            # x = recognition.posterior_mean(recognition.params,y,u)
            x,_ = recognition(recognition.params,k1,y,u)
            # negative log likelihood
            ll = joint.dynamics.log_prob(params,x,u)
            return  ll.sum()

        fun = vmap(
            lambda y,u: ll(params,key,y,u),
            in_axes=(0,0),
            out_axes=0
        )
        ll_ = fun(y,u)
        '''
        \\log p_{\\theta}(y) = \\log \\int log p_{\theta}(x,y)
            = \\log \\E_{x} p_{\\theta}(x,y)
            \\approx \\log \\sum_{k} p_{\\theta}(x_k,y) where x_k \\sim p(x_k)
            = logsumexp(\\log p_{\\theta}(x_k,y))
        '''
        nll = -jax.scipy.special.logsumexp(ll_)

        return nll

    @jit
    def update(params,key,y,u,i,opt_state):
        loss, grads = value_and_grad(batch_ll)(params,key,y,u)
        opt_state = opt_update(i, grads, opt_state)
        params = get_params(opt_state)
        return loss, opt_state, params


    pbar = trange(n_iter)
    pbar.set_description('jit compiling ...')

    losses = []
    for i in pbar:
        key, k1 = jxr.split(key,2)
        loss, opt_state, params = update(params,k1,y,u,i,opt_state)
        losses.append(loss)

        if i % 10 == 0:
            pbar.set_description('Log Likelihood: {:.2f}'.format(loss))

    joint.dynamics.set_params(params)
    
    return losses