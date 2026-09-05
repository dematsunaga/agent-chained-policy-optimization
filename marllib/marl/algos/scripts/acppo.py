# MIT License

# Copyright (c) 2023 Replicable-MARL
# Copyright (c) 2026 ACPO

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import random
from ray import tune
from ray.tune.utils import merge_dicts
from ray.tune import CLIReporter
from marllib.marl.algos.core.AC.acppo import ACPPOTrainer
from marllib.marl.algos.utils.setup_utils import AlgVar
from marllib.marl.algos.utils.log_dir_util import available_local_dir
from marllib.marl.algos.scripts.coma import restore_model
from ray.rllib.agents.ppo.ppo import DEFAULT_CONFIG as PPO_CONFIG
from ray.rllib.models import ModelCatalog
import json
from typing import Any, Dict
from ray.tune.analysis import ExperimentAnalysis
from ray.tune.integration.wandb import WandbLoggerCallback
from ray.tune.logger import JsonLogger, CSVLogger

def run_acppo(model: Any, exp: Dict, run: Dict, env: Dict,
              stop: Dict, restore: Dict) -> ExperimentAnalysis:
    """ This script runs the Agent-Chained Proximal Policy Optimisation (ACPPO) algorithm using Ray RLlib.
    Args:
        :params model (str): The name of the model class to register.
        :params exp (dict): A dictionary containing all the learning settings.
        :params run (dict): A dictionary containing all the environment-related settings.
        :params env (dict): A dictionary specifying the condition for stopping the training.
        :params restore (bool): A flag indicating whether to restore training/rendering or not.

    Returns:
        ExperimentAnalysis: Object for experiment analysis.

    Raises:
        TuneError: Any trials failed and `raise_on_failed_trial` is True.
    """
    _param = AlgVar(exp)

    """
    for bug mentioned https://github.com/ray-project/ray/pull/20743
    make sure sgd_minibatch_size > max_seq_len
    """

    ModelCatalog.register_custom_model(
        "Agent_Chained_Model", model)

    train_batch_size = _param["batch_episode"] * env["episode_limit"]
    # if "fixed_batch_timesteps" in exp:
    #     train_batch_size = exp["fixed_batch_timesteps"]
    sgd_minibatch_episode = _param.get("sgd_minibatch_episode", _param["batch_episode"])
    sgd_minibatch_size = sgd_minibatch_episode * env["episode_limit"]
    episode_limit = env["episode_limit"]
    while sgd_minibatch_size < episode_limit:
        sgd_minibatch_size *= 2

    batch_mode = _param["batch_mode"]
    lr = _param["lr"]
    clip_param = _param["clip_param"]
    vf_clip_param = _param["vf_clip_param"]
    use_gae = _param["use_gae"]
    gae_lambda = _param["lambda"]
    kl_coeff = _param["kl_coeff"]
    num_sgd_iter = _param["num_sgd_iter"]
    vf_loss_coeff = _param["vf_loss_coeff"]
    entropy_coeff = _param["entropy_coeff"]
    grad_clip = _param.get("grad_clip", None)
    min_lr_schedule = _param.get("min_lr_schedule", lr)
    back_up_config = merge_dicts(exp, env)
     # clean for grid_search
    back_up_config.pop("algo_args")  
    # for acppo
    vf_use_prev_agent_policies = _param["vf_use_prev_agent_policies"]
    use_agent_chained_gae = _param["use_agent_chained_gae"]
    use_prev_agent_policies = _param["use_prev_agent_policies"]
    back_up_config["vf_use_prev_agent_policies"] = vf_use_prev_agent_policies
    back_up_config["use_agent_chained_gae"] = use_agent_chained_gae
    back_up_config["use_prev_agent_policies"] = use_prev_agent_policies
    
    prev_agent_policy_access = _param.get("prev_agent_policy_access", False)
    back_up_config["prev_agent_policy_access"] = prev_agent_policy_access

    back_up_config["use_belief_networks"] = _param.get("use_belief_networks", False)
    back_up_config["belief_lr"] = _param.get("belief_lr", 0.001)
    back_up_config["belief_hidden_size"] = _param.get("belief_hidden_size", 64)
    if prev_agent_policy_access:
        back_up_config["use_prev_agent_policies"] = True
        use_prev_agent_policies = True

    config = {
        "seed": back_up_config["seed"],
        "batch_mode": batch_mode,
        "train_batch_size": train_batch_size,
        "sgd_minibatch_size": sgd_minibatch_size,
        "lr": lr if restore is None else 1e-10,
        "entropy_coeff": entropy_coeff,
        "num_sgd_iter": num_sgd_iter,
        "clip_param": clip_param,
        "use_gae": use_gae,
        "lambda": gae_lambda,
        "vf_loss_coeff": vf_loss_coeff,
        "kl_coeff": kl_coeff,
        "vf_clip_param": vf_clip_param,
        "lr_schedule": [
            (0, lr),
            (int(exp['stop_timesteps']), float(min_lr_schedule)),
        ],
        # "clip_actions": True if "mujoco" in exp["env"] else False,
        "grad_clip": grad_clip,
        "model": {
            "custom_model": "Agent_Chained_Model",
            "custom_model_config": back_up_config,
            "max_seq_len": episode_limit,
        },
    }
    config.update(run)

    report_interval = 100000
    old_eval_interval = 50  # ray.yaml default
    config["timesteps_per_iteration"] = report_interval
    config["evaluation_interval"] = max(
        1, -(-old_eval_interval * train_batch_size // report_interval))

    algorithm = exp["algorithm"]
    
    if vf_use_prev_agent_policies and use_agent_chained_gae and use_prev_agent_policies:
        algorithm += "_full"
    else:
        if vf_use_prev_agent_policies:
            algorithm += "_vf-prev-agent-policies"
        if use_agent_chained_gae:
            algorithm += "_ac-gae"
        if use_prev_agent_policies:
            algorithm += "_prev-agent-policies"
    map_name = exp["env_args"]["map_name"]
    arch = exp["model_arch_args"]["core_arch"]
    RUNNING_NAME = back_up_config["exp_name"]+ '_' + '_'.join([algorithm, arch, map_name])
    wandb_callback = WandbLoggerCallback(
        project = back_up_config["env"],
        entity = back_up_config["wandb_entity"],
        name = RUNNING_NAME,
        dir = available_local_dir if exp["local_dir"] == "" else exp["local_dir"],
        job_type = "training",
        resume = "allow",
        id = None
    )
    model_path = restore_model(restore, exp)

    results = tune.run(ACPPOTrainer,
                       name=RUNNING_NAME,
                       checkpoint_at_end=exp['checkpoint_end'],
                       checkpoint_freq=exp['checkpoint_freq'],
                       restore=model_path,
                       stop=stop,
                       config=config,
                       verbose=0,
                       progress_reporter=CLIReporter(max_report_frequency=999999),
                       callbacks=[wandb_callback],
                       loggers=(JsonLogger,),
                       local_dir=available_local_dir if exp["local_dir"] == "" else exp["local_dir"])

    return results
