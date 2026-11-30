# %%
# -*- coding: utf-8 -*-
"""
@author: Amin
"""

import models
import inference
import visualizations
import simulations
import utils
import params
import jax.numpy as jnp
import jax.random as jxr
import jax
from jax import vmap

import argparse
import yaml

import os

# %%
def get_args():
    '''Parsing the arguments when this file is called from console
    '''
    parser = argparse.ArgumentParser(description='Runner for CCM',formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--config', '-c', metavar='Configuration',help='Configuration file address',default='/')
    parser.add_argument('--output', '-o', metavar='Output',help='Folder to save the output and results',default='/')
    
    return parser.parse_args()

# %%
if __name__ == '__main__':

    # Read parameters from config file
    args = get_args()
    with open(args.config, 'r') as stream: pm = yaml.safe_load(stream)

    stim_params, dataset_params, model_params, variational_params = pm['stim_params'], pm['dataset_params'], pm['model_params'], pm['variational_params']

    seed = pm['model_params']['seed']
    file = args.output

    if not os.path.exists(file): os.makedirs(file)


    key = jax.random.PRNGKey(seed)
    k1, key = jax.random.split(key,2)

    if "N" in dataset_params:
        C = jxr.normal(k1,shape=(dataset_params['N'],dataset_params['D']))
        dataset_params['C_obs'] = C


    dataloader = eval('simulations.'+dataset_params['class'])(dataset_params)

    k1, key = jax.random.split(key,2)
    u = []
    for i in range(dataset_params['K']):
        u_,_ = utils.stimulation_protocol(
            k1,time_st=0,time_en=dataset_params['T'],
            dt=dataset_params['dt'],N=dataset_params['D'],
            stimulated=jnp.arange(dataset_params['D']),
            amplitude=stim_params['stim_amplitude']*jnp.ones(dataset_params['D']),
            stim_d=stim_params['stim_d'],
            repetition=stim_params['repetition'],
            sigma=stim_params['stim_sigma']
        )
        u.append(u_)

    u = jnp.array(u)

    t,x_ = dataloader.run(
        dataset_params['T'],dt=dataset_params['dt'],u=u,
        x0=jxr.normal(
            k1,shape=(dataset_params['K'],dataset_params['D'])
        )
    )
    y_ = dataloader.obs(x_)

    
    y = y_.transpose(1,0,2)
    x = x_.transpose(1,0,2)

    K,T,N = y.shape

    print(K,T,N)
    
    # Create model instances used for fitting
    k1, key = jax.random.split(key,2)

    initial_params = params.ParamsNormal(
        mu = jnp.zeros(model_params['D']),
        scale_tril = model_params['dt']*jnp.eye(model_params['D'])
    )

    initial = models.InitialCondition(model_params['D'],initial_params)

    dynamics_name = model_params.get('dynamics', 'LinearDynamics')
    if dynamics_name == 'LinearDynamics':
        dyn_params = params.ParamsLinearDynamics(
            scale_tril = model_params['dt']*jnp.eye(model_params['D']),
            A = jxr.normal(k1, shape=(model_params['D'],model_params['D'])),
            B = jnp.eye(model_params['D']),
            initial = initial_params
        )

        dyn_config = model_params.get('lds_params', {'train_B': False, 'sparsity': 0.0, 'interventional': True})

        dynamics = models.LinearDynamics(
            D=model_params['D'],
            M=model_params['D'],
            initial=initial,
            params=dyn_params,
            dt=model_params['dt'],
            train_B=dyn_config['train_B'],
            sparsity=dyn_config['sparsity'] if dyn_config['train_B'] else 0.,
            interventional=dyn_config['interventional']
        )
    elif dynamics_name == 'AnalyticMLPDynamics':
        dyn_params = params.ParamsMLPDynamics(
            scale_tril = model_params['dt']*jnp.eye(model_params['D']),
            mlp_params = None,
            B = jnp.eye(model_params['D']),
            initial = initial_params
        )

        dyn_config = model_params.get('mlp_params', {})

        dynamics = models.AnalyticMLPDynamics(
            D=model_params['D'],
            M=model_params['D'],
            initial=initial,
            params=dyn_params,
            dt=model_params['dt'],
            train_B=dyn_config.get('train_B', False),
            interventional=dyn_config.get('interventional', True),
            hidden_dim=dyn_config.get('hidden_dim', 100),
            num_hidden_layers=dyn_config.get('num_hidden_layers', 1),
            activation=dyn_config.get('activation', 'gelu'),
            init_scale=dyn_config.get('init_scale', 0.01),
            key=k1
        )
    else:
        raise ValueError(f"Unknown dynamics model: {dynamics_name}")

        
    likelihood_params = params.ParamsConditionalNormal(
        scale_tril = model_params['likelihood_noise_scale']*jnp.eye(N)
    )
    likelihood = eval('models.'+model_params['likelihood'])(
        N,likelihood_params
    )


    k1, key = jax.random.split(key,2)
    emission = eval('models.'+model_params['emission'])(
        model_params['D'],
        N,
        key=k1,
        **model_params['emission_params']
    )
    
    joint = models.fLDS(dynamics,emission,likelihood)

    k1, key = jax.random.split(key,2)

    # Create recognition instance for inference
    recognition = inference.AmortizedTransformer(
        D=model_params['D'],N=N,M=model_params['D'],T=T,key=k1,
        interventional=dyn_config.get('interventional', True)
    )

    # Run inference
    k1, key = jax.random.split(key,2)

    loss = inference.infer(
        k1,joint,recognition,y,u,
        n_iter=variational_params['n_iter'],
        step_size=variational_params['step_size'],
        gamma=variational_params['gamma']
    )

    # Visualize loss
    visualizations.plot_loss(
        loss,ylabel='ELBO',save=True,file=file+'loss'
    )   
    
    k1, k2, key = jxr.split(key,3)



    # TODO(amin): Test data?
    x_smooth = vmap(
        lambda y,u: recognition(recognition.params,k1,y,u)[0],
        in_axes=(0,0),out_axes=0
    )(y,u)

    mean = vmap(
        lambda x: emission(emission.params,x),
        in_axes=(0),out_axes=0
    )(x_smooth)

    y_smooth = vmap(
        lambda mu: likelihood.sample(likelihood_params,mu,key=k2),
        in_axes=(0),out_axes=0
    )(mean)


    # Rollout Metric for Future Latents Prediction
    k1, key = jxr.split(key,2)
    u_eval = []
    for i in range(K):
        k1, key = jxr.split(key,2)
        amplitude=jxr.uniform(
            k1, shape=(dataset_params['D'],), 
            minval=-stim_params['stim_amplitude_eval_max'], maxval=stim_params['stim_amplitude_eval_max']
        )

        u_,_ = utils.stimulation_protocol(
            k1, time_st=0, time_en=dataset_params['T'], dt=dataset_params['dt'], N=dataset_params['D'], stimulated=jnp.arange(dataset_params['D']),amplitude=amplitude,stim_d=stim_params['stim_d'],repetition=stim_params['repetition'], sigma=stim_params['stim_sigma']
        )
        u_eval.append(u_)

    u_eval = jnp.array(u_eval)

    k1, key = jxr.split(key,2)
    _,x_eval = dataloader.run(
        dataset_params['T'],dt=dataset_params['dt'],u=u_eval,
        x0=jxr.normal(k1,shape=(K,dataset_params['D']))
    )
    y_eval = dataloader.obs(x_eval)


    y_eval = y_eval.transpose(1,0,2)
    x_eval = x_eval.transpose(1,0,2)

    k1, k2, key = jxr.split(key,3)

    x_smooth_eval = vmap(
        lambda y,u: recognition(recognition.params,k1,y,u)[0],
        in_axes=(0,0),out_axes=0
    )(y_eval,u_eval)


    T_bins = x_eval.shape[1]
    T_encode = 1  
    T_rollout = T_bins - T_encode

    # Extract initial state for rollout from the smoothed latents
    x0_inferred = x_smooth_eval[:, T_encode - 1, :]
    u_rollout = u_eval[:, T_encode - 1:, :]
    x_true_eval = x_eval[:, T_encode:, :]
    u_eval = u_eval[:, T_encode:, :]

    # Use the dynamics model to predict forward T_rollout steps
    k_rollout, key = jxr.split(key, 2)
    rollout_fn = vmap(
        lambda x0_val, u_val: dynamics.mean(dynamics.params, T_rollout + 1, k_rollout, x0=x0_val, u=u_val),
        in_axes=(0, 0)
    )
    x_rollout_full = rollout_fn(x0_inferred, u_rollout)

    # Exclude x0 from the evaluation
    x_rollout_eval = x_rollout_full[:, T_encode:, :]


    y_true_eval = y_eval[:, T_encode:, :]
    y_rollout_eval = vmap(
        lambda x: emission(emission.params, x),
        in_axes=(0), out_axes=0
    )(x_rollout_eval)

    mask = (u_eval == 0).all(axis=-1)


    stim_frac = lambda u: jnp.count_nonzero(u)/len(u)
    stats = {
        'stim_d': stim_frac(u.flatten()),
        'x-corr-train': jnp.corrcoef(x[u==0].flatten(),x_smooth[u==0].flatten())[0,1],
        'y-corr-train': jnp.corrcoef(y.flatten(),y_smooth.flatten())[0,1],
        'x-rollout-corr': jnp.corrcoef(x_true_eval[u_eval == 0].flatten(), x_rollout_eval[u_eval == 0].flatten())[0, 1],
        'y-rollout-corr': jnp.corrcoef(y_true_eval[mask].flatten(),y_rollout_eval[mask].flatten())[0, 1]
    }

    if hasattr(dynamics.params, 'A'):
        stats['lds_A'] = dynamics.params.A
    if 'A' in dataloader.pm:
        stats['A'] = dataloader.pm['A']
    

    jnp.save(file+'stats',stats)
