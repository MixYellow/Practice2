'''PandaPickCube. Отдельный процесс для каждого обучения и каждой оценки.'''
import json, sys, time, random
from pathlib import Path
import numpy as np
import torch, jax
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

def settings(size):
    if Path('course/config.py').exists():
        sys.path.insert(0,str(Path('course').resolve()))
        from config import build_runner_cfg, ENV_NAME
        assert ENV_NAME == 'PandaPickCube'
        return build_runner_cfg(size)
    from mujoco_playground.config import manipulation_params
    options = manipulation_params.rsl_rl_config('PandaPickCube').to_dict()
    options.pop('policy',None)
    for role in ('actor','critic'):
        options[role] = dict(hidden_dims=[512,256,128], activation='elu',
                             class_name='rsl_rl.models.mlp_model.MLPModel')
    options['actor']['distribution_cfg']=dict(init_std=1.0,
        class_name='rsl_rl.modules.distribution.GaussianDistribution')
    options['obs_groups']=dict(actor=['state'],critic=['privileged_state' if isinstance(size,dict) else 'state'])
    return options

def evaluate(world,agent,steps,count):
    reset,advance=jax.jit(world.reset),jax.jit(world.step)
    results=[]
    for seed in range(42,42+count):
        s=reset(jax.random.PRNGKey(seed))
        peak=float(s.data.qpos[11])
        for tick in range(steps):
            obs=s.obs['state'] if isinstance(s.obs,dict) else s.obs
            with torch.no_grad():
                action=agent({'state':wrapper_torch._jax_to_torch(obs)}).clamp(-1,1)
            s=advance(s,wrapper_torch._torch_to_jax(action.reshape(-1)))
            peak=max(peak,float(s.data.qpos[11]))
            if bool(s.done): break
        xyz=np.asarray(s.data.qpos[9:12],dtype=float)
        goal=np.asarray(s.info['target_pos'],dtype=float).reshape(3)
        distance=float(np.linalg.norm(xyz-goal))
        if not np.isfinite(distance): raise ValueError('Некорректная позиция куба')
        row=dict(seed=seed,steps=tick+1,peak_m=peak,grasp=peak>0.2,distance_m=distance,success=distance<0.05)
        results.append(row)
        print(row,flush=True)
    return results

def main():
    job=json.loads(sys.argv[1])
    target=Path(job['path'])
    check=job.get('model')
    seed=42 if check else 1
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    jax.config.update('jax_default_matmul_precision','highest')
    assert torch.cuda.is_available() and jax.default_backend()=='gpu','Нужен GPU для PyTorch и JAX'
    env_cfg=registry.get_default_config('PandaPickCube')
    scales=env_cfg.reward_config.scales
    for key,value in dict(box_target=8.,robot_target_qpos=.3,gripper_box=4.,no_floor_collision=.25).items():
        if not np.isclose(getattr(scales,key),value): raise ValueError('Проверьте исходный вес '+key)
    if not check:
        for key,value in job['change'].items(): setattr(scales,key,value)
    world=registry.load('PandaPickCube',config=env_cfg)
    batch=wrapper_torch.RSLRLBraxWrapper(world,num_actors=1 if check else job['n'],
        seed=1,episode_length=env_cfg.episode_length,action_repeat=1,device_rank=0)
    batch.cfg={}
    cfg=settings(world.observation_size)
    cfg.update(seed=1,max_iterations=job['iterations'],save_interval=50)
    if not check:
        (target/'config.json').write_text(json.dumps(dict(job=job,ppo=cfg,weights=scales.to_dict()),indent=2,default=str))
    runner=OnPolicyRunner(batch,cfg,str(target/'eval' if check else target),device='cuda:0')
    if check:
        runner.load(check,map_location='cuda:0')
        results=evaluate(world,runner.get_inference_policy(device='cuda:0'),env_cfg.episode_length,job['episodes'])
        (target/'episodes.json').write_text(json.dumps(results,indent=2))
    else:
        start=time.monotonic()
        runner.learn(num_learning_iterations=job['iterations'],init_at_random_ep_len=False)
        (target/'seconds.txt').write_text(str(time.monotonic()-start))
if __name__=='__main__': main()
