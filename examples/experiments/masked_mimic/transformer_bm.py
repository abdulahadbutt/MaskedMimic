# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""MaskedMimic transformer experiment with BeyondMimic-style rewards.

Combines the MaskedMimic transformer-based architecture with BeyondMimic reward
formulations (Gaussian kernels) and domain randomization. Uses reduced-coords
observations throughout for deployment compatibility.

Naming convention:
- transformer: MaskedMimic uses a transformer-based prior network
- bm: BeyondMimic-style rewards and domain randomization
"""

import argparse

from protomotions.robot_configs.base import RobotConfig, ControlType
from protomotions.simulator.base_simulator.config import (
    SimulatorConfig,
    ActionNoiseDomainRandomizationConfig,
    FrictionDomainRandomizationConfig,
    CenterOfMassDomainRandomizationConfig,
    ObservationNoiseDomainRandomizationConfig,
    PushDomainRandomizationConfig,
    DomainRandomizationConfig,
)
from protomotions.components.terrains.config import (
    TerrainConfig,
    TerrainSimConfig,
    CombineMode,
)
from protomotions.envs.base_env.config import EnvConfig
from protomotions.agents.masked_mimic.config import MaskedMimicAgentConfig
from protomotions.components.scene_lib import SceneLibConfig
from protomotions.components.motion_lib import MotionLibConfig


NUM_FUTURE_STEPS = 5
# TOTAL_STORED_HISTORICAL_STEPS must be >= expert's num_state_history_steps
# (g1-bones-deploy expert requires 32)
TOTAL_STORED_HISTORICAL_STEPS = 32
NUM_HISTORICAL_CONDITIONED_STEPS = 3


def _future_step_horizon(future_steps):
    """Resolve MimicControlConfig.future_steps (int count or explicit offset list)
    to a (num_steps, max_offset) pair so int and list specs can be compared."""
    if isinstance(future_steps, int):
        return future_steps, future_steps
    return len(future_steps), max(future_steps)


def additional_experiment_arguments(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--expert-model-path",
        type=str,
        default=None,
        help="Path to expert model checkpoint for distillation training",
    )


def terrain_config(args: argparse.Namespace):
    return TerrainConfig(
        sim_config=TerrainSimConfig(
            static_friction=0.01,
            dynamic_friction=0.01,
            restitution=0.0,
            combine_mode=CombineMode.AVERAGE,
        )
    )


def scene_lib_config(args: argparse.Namespace):
    scene_file = args.scenes_file if hasattr(args, "scenes_file") else None
    return SceneLibConfig(scene_file=scene_file)


def motion_lib_config(args: argparse.Namespace):
    return MotionLibConfig(motion_file=args.motion_file)


def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> EnvConfig:
    import torch
    from protomotions.envs.motion_manager.config import MimicMotionManagerConfig
    from protomotions.envs.context_views import EnvContext
    from protomotions.envs.mdp_component import MdpComponent
    from protomotions.envs.control.masked_mimic_control import MaskedMimicControlConfig
    from protomotions.envs.component_factories import (
        reduced_coords_obs_factory,
        historical_reduced_coords_obs_factory,
        mimic_target_poses_reduced_coords_factory,
        previous_actions_factory,
        action_smoothness_factory,
        global_anchor_pos_rew_factory,
        global_anchor_ori_rew_factory,
        relative_body_pos_rew_factory,
        relative_body_ori_rew_factory,
        global_body_lin_vel_rew_factory,
        global_body_ang_vel_rew_factory,
        anchor_pos_error_term_factory,
        anchor_ori_error_term_factory,
        relative_body_pos_error_term_factory,
        tracking_error_term_factory,
        gt_error_factory,
        gr_error_factory,
        max_joint_error_factory,
    )
    from protomotions.envs.obs import (
        compute_historical_poses_with_time_reduced_coords,
        compute_target_poses_only,
        compute_target_masks_only,
        compute_target_time_offsets,
        to_float,
    )
    from protomotions.envs.rewards import compute_soft_pos_limit_rew
    from protomotions.envs.action import make_pd_action_config

    control_components = {
        "masked_mimic": MaskedMimicControlConfig(
            num_masked_future_steps=NUM_FUTURE_STEPS,
            future_steps=1,
            bootstrap_on_episode_end=True,
            time_alpha=2.0,
            time_beta=5.0,
            repeat_mask_probability=0.8,
            force_max_conditioned_bodies_prob=0.1,
            force_small_num_conditioned_bodies_prob=0.1,
            visible_target_pose_prob=0.8,
        ),
    }

    conditionable_body_ids = torch.tensor(
        [
            robot_cfg.kinematic_info.body_names.index(name)
            for name in robot_cfg.trackable_bodies_subset
        ],
        dtype=torch.long,
    )

    observation_components = {
        # Reduced-coords actor observations (noisy for domain randomization)
        "noisy_reduced_coords_obs": reduced_coords_obs_factory(use_noisy=True),
        "noisy_historical_reduced_coords_obs": historical_reduced_coords_obs_factory(
            use_noisy=True
        ),
        "noisy_mimic_reduced_coords_target_poses": mimic_target_poses_reduced_coords_factory(
            use_noisy=True
        ),
        "previous_actions": previous_actions_factory(history_steps=1),
        # Historical actions for encoder
        "historical_previous_actions": previous_actions_factory(
            history_steps=TOTAL_STORED_HISTORICAL_STEPS
        ),
        # Masked mimic specific observations
        "masked_mimic_target_poses": MdpComponent(
            compute_func=compute_target_poses_only,
            dynamic_vars={
                "current_state_body_pos": EnvContext.current.rigid_body_pos,
                "current_state_body_rot": EnvContext.current.rigid_body_rot,
                "masked_mimic_ref_pos": EnvContext.masked_mimic.ref_pos,
                "masked_mimic_ref_rot": EnvContext.masked_mimic.ref_rot,
                "masked_mimic_target_bodies_masks": EnvContext.masked_mimic.target_bodies_masks,
            },
            static_params={
                "conditionable_body_ids": conditionable_body_ids,
                "include_root_relative": True,
            },
        ),
        "masked_mimic_target_masks": MdpComponent(
            compute_func=compute_target_masks_only,
            dynamic_vars={
                "masked_mimic_target_bodies_masks": EnvContext.masked_mimic.target_bodies_masks,
            },
            static_params={"conditionable_body_ids": conditionable_body_ids},
        ),
        "masked_mimic_target_times": MdpComponent(
            compute_func=compute_target_time_offsets,
            dynamic_vars={
                "masked_mimic_time_offsets": EnvContext.masked_mimic.time_offsets,
            },
        ),
        "historical_pose_obs": MdpComponent(
            compute_func=compute_historical_poses_with_time_reduced_coords,
            dynamic_vars={
                "historical_dof_pos": EnvContext.historical.dof_pos,
                "historical_dof_vel": EnvContext.historical.dof_vel,
                "historical_root_local_ang_vel": EnvContext.historical.root_local_ang_vel,
                "historical_root_rot": EnvContext.historical.root_rot,
                "historical_anchor_rot": EnvContext.historical.anchor_rot,
                "dt": EnvContext.dt,
            },
            static_params={
                "history_steps": NUM_HISTORICAL_CONDITIONED_STEPS,
                "w_last": True,
            },
        ),
        "masked_mimic_target_poses_masks": MdpComponent(
            compute_func=to_float,
            dynamic_vars={"x": EnvContext.masked_mimic.target_poses_masks},
        ),
        "masked_mimic_target_bodies_masks": MdpComponent(
            compute_func=to_float,
            dynamic_vars={"x": EnvContext.masked_mimic.target_bodies_masks},
        ),
    }

    expert_model_path = getattr(args, "expert_model_path", None)
    if expert_model_path:
        from protomotions.agents.masked_mimic.utils import (
            load_expert_configs,
            get_expert_observation_components,
        )

        expert_configs = load_expert_configs(expert_model_path)
        expert_env_config = expert_configs["env"]
        expert_agent_config = expert_configs["agent"]

        expert_history_steps = getattr(expert_env_config, "num_state_history_steps", 0)
        assert TOTAL_STORED_HISTORICAL_STEPS >= expert_history_steps, (
            f"Insufficient history: current={TOTAL_STORED_HISTORICAL_STEPS}, "
            f"expert requires={expert_history_steps}"
        )

        if (
            hasattr(expert_env_config, "control_components")
            and expert_env_config.control_components
        ):
            for ctrl_cfg in expert_env_config.control_components.values():
                expert_future = getattr(ctrl_cfg, "future_steps", None)
                if expert_future is not None:
                    masked_mimic_cfg = control_components["masked_mimic"]
                    current_count, current_horizon = _future_step_horizon(
                        masked_mimic_cfg.future_steps
                    )
                    expert_count, expert_horizon = _future_step_horizon(expert_future)
                    if expert_count > current_count or expert_horizon > current_horizon:
                        masked_mimic_cfg.future_steps = expert_future

        expert_obs_components = get_expert_observation_components(
            expert_env_config,
            expert_agent_config,
            existing_obs_keys=list(observation_components.keys()),
        )
        observation_components.update(expert_obs_components)

    termination_components = {
        "bad_ref_pos": anchor_pos_error_term_factory(threshold=0.5),
        "bad_ref_ori": anchor_ori_error_term_factory(threshold=0.8),
        "bad_motion_body_pos": relative_body_pos_error_term_factory(threshold=0.25),
        "tracking_error": tracking_error_term_factory(threshold=0.25),
    }

    reward_components = {
        "global_anchor_pos": global_anchor_pos_rew_factory(weight=0.5, sigma=0.3),
        "global_anchor_ori": global_anchor_ori_rew_factory(weight=0.5, sigma=0.4),
        "relative_body_pos": relative_body_pos_rew_factory(
            weight=1.0, sigma=0.3, use_region_weights=True
        ),
        "relative_body_ori": relative_body_ori_rew_factory(
            weight=1.0, sigma=0.4, use_region_weights=True
        ),
        "body_lin_vel": global_body_lin_vel_rew_factory(
            weight=1.0, sigma=1.0, use_region_weights=True
        ),
        "body_ang_vel": global_body_ang_vel_rew_factory(
            weight=1.0, sigma=3.14, use_region_weights=True
        ),
        "action_rate": action_smoothness_factory(weight=-0.1),
        "limits_dof_pos": MdpComponent(
            compute_func=compute_soft_pos_limit_rew,
            dynamic_vars={"dof_pos": EnvContext.current.dof_pos},
            static_params={
                "dof_limits_lower": robot_cfg.kinematic_info.dof_limits_lower,
                "dof_limits_upper": robot_cfg.kinematic_info.dof_limits_upper,
                "weight": -100.0,
            },
        ),
    }

    return EnvConfig(
        ref_respawn_offset=0.01,
        ref_contact_smooth_window=7,
        max_episode_length=1000,
        num_state_history_steps=TOTAL_STORED_HISTORICAL_STEPS,
        control_components=control_components,
        observation_components=observation_components,
        termination_components=termination_components,
        reward_components=reward_components,
        action_config=make_pd_action_config(robot_cfg),
        motion_manager=MimicMotionManagerConfig(
            init_start_prob=0.2,
            resample_on_reset=True,
            realign_motion_with_humanoid_on_each_step=False,
        ),
    )


def agent_config(
    robot_config: RobotConfig, env_config: EnvConfig, args: argparse.Namespace
) -> MaskedMimicAgentConfig:
    from protomotions.agents.masked_mimic.config import (
        MaskedMimicModelConfig,
        VaeConfig,
        VaeNoiseType,
        KLDScheduleConfig,
    )
    from protomotions.agents.common.config import (
        ObsProcessorConfig,
        MLPLayerConfig,
        ModuleContainerConfig,
        MLPWithConcatConfig,
        TransformerConfig,
        ModuleOperationReshapeConfig,
        ModuleOperationForwardConfig,
    )
    from protomotions.agents.base_agent.config import OptimizerConfig
    from protomotions.agents.evaluators.config import MimicEvaluatorConfig
    from protomotions.envs.component_factories import (
        gt_error_factory,
        gr_error_factory,
        max_joint_error_factory,
    )

    transformer_token_size = 512
    transformer_encoder_widths = 256
    vae_latent_dim = 64

    encoder_config = ModuleContainerConfig(
        in_keys=[
            "noisy_reduced_coords_obs",
            "noisy_mimic_reduced_coords_target_poses",
            "masked_mimic_target_poses",
            "masked_mimic_target_bodies_masks",
            "masked_mimic_target_times",
            "masked_mimic_target_poses_masks",
        ],
        out_keys=["encoder_mu", "encoder_logvar"],
        models=[
            ObsProcessorConfig(
                in_keys=["noisy_reduced_coords_obs"],
                out_keys=["noisy_reduced_coords_obs_norm"],
                normalize_obs=True,
                norm_clamp_value=5,
                module_operations=[ModuleOperationForwardConfig()],
            ),
            ObsProcessorConfig(
                in_keys=["noisy_mimic_reduced_coords_target_poses"],
                out_keys=["noisy_mimic_reduced_coords_target_poses_norm"],
                normalize_obs=True,
                norm_clamp_value=5,
                module_operations=[ModuleOperationForwardConfig()],
            ),
            ObsProcessorConfig(
                in_keys=["masked_mimic_target_poses"],
                out_keys=["masked_mimic_target_poses_norm"],
                normalize_obs=True,
                norm_clamp_value=5,
                module_operations=[ModuleOperationForwardConfig()],
            ),
            ObsProcessorConfig(
                in_keys=["masked_mimic_target_times"],
                out_keys=["masked_mimic_target_times_norm"],
                normalize_obs=True,
                norm_clamp_value=5,
                module_operations=[ModuleOperationForwardConfig()],
            ),
            MLPWithConcatConfig(
                in_keys=[
                    "noisy_reduced_coords_obs_norm",
                    "noisy_mimic_reduced_coords_target_poses_norm",
                    "masked_mimic_target_poses_norm",
                    "masked_mimic_target_bodies_masks",
                    "masked_mimic_target_times_norm",
                    "masked_mimic_target_poses_masks",
                ],
                out_keys=["encoder_trunk_out"],
                num_out=512,
                layers=[MLPLayerConfig(units=1024, activation="relu") for _ in range(5)],
                output_activation="relu",
            ),
            MLPWithConcatConfig(
                in_keys=["encoder_trunk_out"],
                out_keys=["encoder_mu"],
                num_out=vae_latent_dim,
                layers=[
                    MLPLayerConfig(units=256, activation="relu"),
                    MLPLayerConfig(units=128, activation="relu"),
                ],
            ),
            MLPWithConcatConfig(
                in_keys=["encoder_trunk_out"],
                out_keys=["encoder_logvar"],
                num_out=vae_latent_dim,
                layers=[
                    MLPLayerConfig(units=256, activation="relu"),
                    MLPLayerConfig(units=128, activation="relu"),
                ],
            ),
        ],
    )

    prior_config = ModuleContainerConfig(
        in_keys=[
            "noisy_reduced_coords_obs",
            "masked_mimic_target_poses",
            "masked_mimic_target_masks",
            "masked_mimic_target_times",
            "masked_mimic_target_poses_masks",
            "historical_pose_obs",
        ],
        out_keys=["prior_mu", "prior_logvar"],
        models=[
            ObsProcessorConfig(
                in_keys=["masked_mimic_target_poses"],
                out_keys=["target_poses_seq"],
                normalize_obs=True,
                norm_clamp_value=5,
                module_operations=[
                    ModuleOperationReshapeConfig(
                        new_shape=["batch_size", NUM_FUTURE_STEPS, -1]
                    ),
                    ModuleOperationForwardConfig(),
                ],
            ),
            ObsProcessorConfig(
                in_keys=["masked_mimic_target_masks"],
                out_keys=["target_masks_seq"],
                normalize_obs=False,
                module_operations=[
                    ModuleOperationReshapeConfig(
                        new_shape=["batch_size", NUM_FUTURE_STEPS, -1]
                    )
                ],
            ),
            ObsProcessorConfig(
                in_keys=["masked_mimic_target_times"],
                out_keys=["target_times_seq"],
                normalize_obs=True,
                norm_clamp_value=5,
                module_operations=[
                    ModuleOperationReshapeConfig(
                        new_shape=["batch_size", NUM_FUTURE_STEPS, -1]
                    ),
                    ModuleOperationForwardConfig(),
                ],
            ),
            ObsProcessorConfig(
                in_keys=["historical_pose_obs"],
                out_keys=["historical_pose_obs_seq"],
                normalize_obs=True,
                norm_clamp_value=5,
                module_operations=[
                    ModuleOperationReshapeConfig(
                        new_shape=["batch_size", NUM_HISTORICAL_CONDITIONED_STEPS, -1]
                    ),
                    ModuleOperationForwardConfig(),
                ],
            ),
            MLPWithConcatConfig(
                in_keys=["noisy_reduced_coords_obs"],
                out_keys=["current_state_token"],
                normalize_obs=True,
                norm_clamp_value=5,
                num_out=transformer_token_size,
                layers=[
                    MLPLayerConfig(units=transformer_encoder_widths, activation="relu")
                    for _ in range(2)
                ],
                module_operations=[
                    ModuleOperationReshapeConfig(new_shape=["batch_size", 1, -1]),
                    ModuleOperationForwardConfig(),
                ],
            ),
            MLPWithConcatConfig(
                in_keys=["target_poses_seq", "target_masks_seq", "target_times_seq"],
                out_keys=["masked_mimic_target_poses_token"],
                normalize_obs=False,
                num_out=transformer_token_size,
                layers=[
                    MLPLayerConfig(units=transformer_encoder_widths, activation="relu")
                    for _ in range(2)
                ],
                module_operations=[
                    ModuleOperationReshapeConfig(
                        new_shape=["batch_size", NUM_FUTURE_STEPS, -1]
                    ),
                    ModuleOperationForwardConfig(),
                ],
            ),
            MLPWithConcatConfig(
                in_keys=["historical_pose_obs_seq"],
                out_keys=["historical_pose_obs_token"],
                normalize_obs=False,
                num_out=transformer_token_size,
                layers=[
                    MLPLayerConfig(units=transformer_encoder_widths, activation="relu")
                    for _ in range(2)
                ],
                module_operations=[
                    ModuleOperationReshapeConfig(
                        new_shape=["batch_size", NUM_HISTORICAL_CONDITIONED_STEPS, -1]
                    ),
                    ModuleOperationForwardConfig(),
                ],
            ),
            TransformerConfig(
                in_keys=[
                    "current_state_token",
                    "masked_mimic_target_poses_token",
                    "historical_pose_obs_token",
                    "masked_mimic_target_poses_masks",
                ],
                out_keys=["transformer_out"],
                transformer_token_size=transformer_token_size,
                latent_dim=transformer_token_size,
                input_and_mask_mapping={
                    "masked_mimic_target_poses_token": "masked_mimic_target_poses_masks"
                },
                output_activation="relu",
            ),
            MLPWithConcatConfig(
                in_keys=["transformer_out"],
                out_keys=["prior_mu"],
                num_out=vae_latent_dim,
                layers=[
                    MLPLayerConfig(units=256, activation="relu"),
                    MLPLayerConfig(units=128, activation="relu"),
                ],
            ),
            MLPWithConcatConfig(
                in_keys=["transformer_out"],
                out_keys=["prior_logvar"],
                num_out=vae_latent_dim,
                layers=[
                    MLPLayerConfig(units=256, activation="relu"),
                    MLPLayerConfig(units=128, activation="relu"),
                ],
            ),
        ],
    )

    trunk_config = ModuleContainerConfig(
        in_keys=["noisy_reduced_coords_obs", "previous_actions", "vae_latent"],
        out_keys=["actor_trunk_out"],
        models=[
            ObsProcessorConfig(
                in_keys=["noisy_reduced_coords_obs"],
                out_keys=["noisy_reduced_coords_obs_norm"],
                normalize_obs=True,
                norm_clamp_value=5,
                module_operations=[ModuleOperationForwardConfig()],
            ),
            ObsProcessorConfig(
                in_keys=["previous_actions"],
                out_keys=["previous_actions_norm"],
                normalize_obs=True,
                norm_clamp_value=5,
                module_operations=[ModuleOperationForwardConfig()],
            ),
            MLPWithConcatConfig(
                in_keys=["noisy_reduced_coords_obs_norm", "previous_actions_norm", "vae_latent"],
                out_keys=["actor_trunk_out"],
                num_out=robot_config.number_of_actions,
                layers=[MLPLayerConfig(units=1024, activation="relu") for _ in range(3)],
                output_activation="tanh",
            ),
        ],
    )

    model_config = MaskedMimicModelConfig(
        encoder=encoder_config,
        prior=prior_config,
        trunk=trunk_config,
        vae=VaeConfig(
            vae_latent_dim=vae_latent_dim,
            vae_noise_type=VaeNoiseType.NORMAL,
            kld_schedule=KLDScheduleConfig(start_epoch=500, end_epoch=2000),
        ),
        optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=2e-5),
    )

    evaluator_config = MimicEvaluatorConfig(
        evaluation_components={
            "gt_error": gt_error_factory(threshold=0.25),
            "gr_error": gr_error_factory(),
            "max_joint_error": max_joint_error_factory(),
        },
    )

    expert_model_path = getattr(args, "expert_model_path", None)

    return MaskedMimicAgentConfig(
        model=model_config,
        batch_size=args.batch_size,
        training_max_steps=args.training_max_steps,
        gradient_clip_val=50.0,
        num_mini_epochs=6,
        evaluator=evaluator_config,
        expert_model_path=expert_model_path,
    )


def configure_robot_and_simulator(
    robot_cfg: RobotConfig, simulator_cfg: SimulatorConfig, args: argparse.Namespace
):
    robot_cfg.control.control_type = ControlType.BUILT_IN_PD
    robot_cfg.control.action_scale = 1.0

    robot_cfg.update_fields(
        contact_bodies=["all_left_foot_bodies", "all_right_foot_bodies"]
    )

    simulator_cfg.domain_randomization = DomainRandomizationConfig(
        action_noise=ActionNoiseDomainRandomizationConfig(
            action_noise_range=(-0.02, 0.02), dof_names=[".*"], dof_indices=None
        ),
        friction=FrictionDomainRandomizationConfig(
            num_buckets=64,
            static_friction_range=(0.6, 3.0),
            dynamic_friction_range=(0.6, 3.0),
            restitution_range=(0.0, 1.0),
            body_names=[".*"],
            body_indices=None,
        ),
        center_of_mass=CenterOfMassDomainRandomizationConfig(
            com_range={"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
            body_names=robot_cfg.common_naming_to_robot_body_names["torso_body_name"],
            body_indices=None,
        ),
        observation_noise=ObservationNoiseDomainRandomizationConfig(
            dof_pos_noise=0.01,
            dof_vel_noise=0.5,
            anchor_ang_vel_noise=0.2,
            anchor_rot_noise=0.05,
        ),
        push=PushDomainRandomizationConfig(
            push_interval_range=(1.0, 3.0),
            max_linear_velocity=(0.5, 0.5, 0.2),
            max_angular_velocity=(0.52, 0.52, 0.78),
        ),
    )


def apply_inference_overrides(
    robot_cfg: RobotConfig,
    simulator_cfg: SimulatorConfig,
    env_cfg: EnvConfig,
    agent_cfg: MaskedMimicAgentConfig,
    terrain_cfg: TerrainConfig,
    motion_lib_cfg: MotionLibConfig,
    scene_lib_cfg: SceneLibConfig,
    args: argparse.Namespace,
):
    from protomotions.utils.config_utils import import_experiment_relative_eval_overrides
    from protomotions.agents.evaluators.config import EvaluatorConfig

    apply_inference_overrides_fn = import_experiment_relative_eval_overrides(
        "../mimic/mlp.py"
    )
    apply_inference_overrides_fn(
        robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args
    )

    if agent_cfg is not None and hasattr(agent_cfg, "expert_model_path"):
        expert_model_path = agent_cfg.expert_model_path

        if expert_model_path is not None and env_cfg is not None:
            if (
                hasattr(env_cfg, "observation_components")
                and env_cfg.observation_components is not None
            ):
                from protomotions.agents.masked_mimic.utils import (
                    load_expert_configs,
                    get_expert_observation_keys,
                )

                expert_configs = load_expert_configs(expert_model_path)
                expert_obs_keys = get_expert_observation_keys(
                    expert_configs["env"], expert_configs["agent"]
                )
                for key in expert_obs_keys:
                    if key in env_cfg.observation_components:
                        del env_cfg.observation_components[key]

        agent_cfg.expert_model_path = None
        agent_cfg.evaluator = EvaluatorConfig()

    # Swap noisy actor obs → clean versions (DR is off; cleaner ONNX input names)
    # Remove encoder-only obs that aren't used by the prior+trunk inference path.
    if env_cfg is not None and env_cfg.observation_components is not None:
        from protomotions.envs.component_factories import reduced_coords_obs_factory

        obs = env_cfg.observation_components
        if "noisy_reduced_coords_obs" in obs:
            obs["noisy_reduced_coords_obs"] = reduced_coords_obs_factory(use_noisy=False)
        for key in (
            "noisy_historical_reduced_coords_obs",
            "noisy_mimic_reduced_coords_target_poses",
            "historical_previous_actions",
        ):
            obs.pop(key, None)

    # Restore normal friction and disable domain randomization
    terrain_cfg.sim_config = TerrainSimConfig(
        static_friction=1.0,
        dynamic_friction=1.0,
        restitution=0.0,
        combine_mode=CombineMode.AVERAGE,
    )
    simulator_cfg.domain_randomization = None
