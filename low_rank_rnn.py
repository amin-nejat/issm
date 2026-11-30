import jax
import jax.numpy as jnp
import optax
import flax.linen as nn
import numpy as np
from tqdm.auto import trange

class LowRankRNN(nn.Module):
    hidden_dim: int
    output_dim: int
    rank: int
    dt: float = 0.1
    tau: float = 1.0

    def setup(self):
        self.M = self.param('M', jax.nn.initializers.normal(1.0 / np.sqrt(self.hidden_dim)), (self.hidden_dim, self.rank))
        self.N = self.param('N', jax.nn.initializers.normal(1.0 / np.sqrt(self.hidden_dim)), (self.hidden_dim, self.rank))
        self.W_in = nn.Dense(self.hidden_dim, use_bias=False, name='W_in')
        self.W_out = nn.Dense(self.output_dim, use_bias=False, name='W_out')
        self.bias = self.param('bias', jax.nn.initializers.zeros, (self.hidden_dim,))

    def __call__(self, inputs, init_state=None):
        # inputs: (seq_len, input_dim)
        if init_state is None:
            init_state = jnp.zeros(self.hidden_dim)

        # Pre-compute external inputs and post-compute outputs outside the scan 
        # to avoid mixing Flax modules inside JAX control flow.
        external_inputs = self.W_in(inputs)

        def step_fn(state, ext_in):
            new_state = self.step(state, ext_in)
            return new_state, new_state

        final_state, states = jax.lax.scan(step_fn, init_state, external_inputs)
        outputs = self.obs(states)
        return states, outputs

    def step(self, state, ext_in):
        rates = jnp.tanh(state)
        recurrent_input = self.M @ (self.N.T @ rates)
        dx = (-state + recurrent_input + ext_in + self.bias) * (self.dt / self.tau)
        return state + dx

    def obs(self, state):
        return self.W_out(jnp.tanh(state))
    



def train(rnn, loader, key, optimizer, opt_state, batch_size=64, num_epochs=100):
    @jax.jit
    def loss_fn(params, x, y):
        def batch_call(x_single):
            return rnn.apply(params, x_single)[1]
        
        preds = jax.vmap(batch_call)(x)
        loss = jnp.mean((preds - y) ** 2)
        return loss
    
    @jax.jit
    def train_step(params, opt_state, x, y):
        loss, grads = jax.value_and_grad(loss_fn)(params, x, y)
        updates, opt_state = optimizer.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss
    
    dummy_inputs, _ = loader.generate_batch(batch_size)
    variables = rnn.init(key, dummy_inputs[0])

    opt_state = optimizer.init(variables)

    params_rnn = variables
    
    pbar = trange(num_epochs)
    pbar.set_description('jit compiling ...')
    
    losses = []
    for epoch in pbar:
        x_batch, y_batch = loader.generate_batch(batch_size)
        params_rnn, opt_state, loss = train_step(params_rnn, opt_state, jnp.array(x_batch), jnp.array(y_batch))
        losses.append(loss)
        if epoch % 10 == 0:
            pbar.set_description(f"Loss: {loss:.4f}")
        rnn.params = params_rnn
        
    return losses
