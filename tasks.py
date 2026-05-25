import torch
import numpy as np
import motornet
# ===== Bimanual arm geometry =====
class BimanualArms:
    """
    Pair of symmetric MotorNet arm effectors in a shared workspace.

    The left effector is mirrored across the x-axis and each shoulder is
    translated by half the configured separation. This shared geometry is
    used by both the reaching and postural-holding tasks.
    """
    def __init__(self, timestep=0.01, arm_separation=0.4):
        """
        Construct paired arm effectors and their world-coordinate offsets.
        
        Args:
            timestep: Simulator time step in seconds.
            arm_separation: Distance between shoulder origins in metres.
        """
        self.timestep = timestep
        self.arm_separation = arm_separation
        
        # Give each arm its own muscle dynamics and effector state.
        muscle_left = motornet.muscle.RigidTendonHillMuscle()
        muscle_right = motornet.muscle.RigidTendonHillMuscle()
        
        self.effector_left = motornet.effector.RigidTendonArm26(
            muscle=muscle_left, 
            timestep=timestep
        )
        self.effector_right = motornet.effector.RigidTendonArm26(
            muscle=muscle_right, 
            timestep=timestep
        )
        
        # Symmetric arms share dimensions, with six muscles per arm.
        self.n_muscles_per_arm = self.effector_left.n_muscles
        self.n_muscles_total = self.n_muscles_per_arm * 2
        self.dof_per_arm = self.effector_left.dof
        self.dof_total = self.dof_per_arm * 2
        
        # Shoulder positions define the world-coordinate reference frame.
        self.shoulder_left = torch.tensor([-arm_separation / 2, 0.0])
        self.shoulder_right = torch.tensor([arm_separation / 2, 0.0])
        
        # Actions contain left-arm muscles followed by right-arm muscles.
        self.muscle_mapping = {
            'left_arm': list(range(0, self.n_muscles_per_arm)),
            'right_arm': list(range(self.n_muscles_per_arm, self.n_muscles_total)),
        }
    
    def get_muscle_mapping(self):
        """Return the muscle indices assigned to each arm."""
        return self.muscle_mapping
    
    def get_effector_left(self):
        """Return the left-arm MotorNet effector."""
        return self.effector_left
    
    def get_effector_right(self):
        """Return the right-arm MotorNet effector."""
        return self.effector_right
    
    def get_effectors(self):
        """Return the left and right effectors."""
        return (self.effector_left, self.effector_right)
    
    def transform_left_to_world(self, pos_local):
        """
        Transform left-arm local kinematics into world coordinates.

        Position and x-velocity are mirrored before applying the shoulder
        translation.
        
        Args:
            pos_local: Position or kinematic state of shape [batch, 2] or
                [batch, 4].
            
        Returns:
            The state in the common bimanual workspace.
        """
        if pos_local.shape[-1] == 2:
            # The two-dimensional representation stores position alone.
            pos_world = pos_local.clone()
            pos_world[:, 0] = -pos_local[:, 0] + self.shoulder_left[0].to(pos_local.device)
            pos_world[:, 1] = pos_local[:, 1] + self.shoulder_left[1].to(pos_local.device)
        else:
            # The four-dimensional representation stores [x, y, vx, vy].
            pos_world = pos_local.clone()
            pos_world[:, 0] = -pos_local[:, 0] + self.shoulder_left[0].to(pos_local.device)
            pos_world[:, 1] = pos_local[:, 1] + self.shoulder_left[1].to(pos_local.device)
            pos_world[:, 2] = -pos_local[:, 2]
        return pos_world
    
    def transform_right_to_world(self, pos_local):
        """
        Transform right-arm local kinematics into world coordinates.
        
        Args:
            pos_local: Position or kinematic state of shape [batch, 2] or
                [batch, 4].
            
        Returns:
            The state in the common bimanual workspace.
        """
        if pos_local.shape[-1] == 2:
            pos_world = pos_local.clone()
            pos_world[:, 0] = pos_local[:, 0] + self.shoulder_right[0].to(pos_local.device)
            pos_world[:, 1] = pos_local[:, 1] + self.shoulder_right[1].to(pos_local.device)
        else:
            pos_world = pos_local.clone()
            pos_world[:, 0] = pos_local[:, 0] + self.shoulder_right[0].to(pos_local.device)
            pos_world[:, 1] = pos_local[:, 1] + self.shoulder_right[1].to(pos_local.device)
        return pos_world

# ===== Bimanual centre-out reaching task =====
class BimanualCentreOutReaching:
    """
    Bimanual centre-out reaching environment.

    Both arms begin at their workspace centres. Each episode samples one of
    eight directions and initialises mirrored targets for the two arms.
    Either target can subsequently be replaced to represent independent
    unimanual or coordinated bimanual reaching objectives.
    """
    def __init__(self, 
                 bimanual_arms=None, 
                 device='cpu', 
                 reach_radius=0.08,
                 timestep=0.01):
        """
        Initialise the reaching environment and its observation layout.
        
        Args:
            bimanual_arms: Shared bimanual geometry. A new instance is
                created when omitted.
            device: Torch device used for environment tensors.
            reach_radius: Distance from start position to each reach target.
            timestep: Simulator time step in seconds.
        """
        self._device = device
        self.reach_radius = reach_radius
        self.timestep = timestep
        
        # Targets are sampled from eight evenly spaced movement directions.
        self.n_targets = 8
        self.target_angles = torch.tensor([i * 2 * np.pi / self.n_targets 
                                          for i in range(self.n_targets)])
        
        if bimanual_arms is None:
            bimanual_arms = BimanualArms(timestep=timestep)
        self.bimanual_arms = bimanual_arms
        
        self.effector_left = bimanual_arms.get_effector_left()
        self.effector_right = bimanual_arms.get_effector_right()
        
        # MotorNet evolves one effector per environment instance.
        self._env_left = _SingleArmEnvWrapper(
            self.effector_left, 
            self._compute_center_joint_angles(),
            device=device
        )
        self._env_right = _SingleArmEnvWrapper(
            self.effector_right, 
            self._compute_center_joint_angles(),
            device=device
        )
        
        # Episode state stores sampled targets and currently configured targets.
        self.targets_left = None
        self.targets_right = None
        self.start_pos_left = None
        self.start_pos_right = None
        
        # Each arm contributes 16 sensor values and 5 target-relative values.
        # Coordination adds distance, relative position and target symmetry.
        self.obs_dim_per_arm = 21
        self.obs_dim_coordination = 4
        self.obs_dim_total = self.obs_dim_per_arm * 2 + self.obs_dim_coordination
        
        # The action activates six muscles for each arm.
        self.action_dim = 12
        
    @property
    def device(self):
        """Return the Torch device used for task tensors."""
        return self._device
    
    @property
    def dt(self):
        """Return the simulator time step in seconds."""
        return self.timestep
    
    def set_current_targets(self, targets_left=None, targets_right=None):
        """
        Set the targets currently exposed to control and error computation.

        Left and right targets can be specified independently for tasks in
        which one hand acts while the other rests, or both hands act together
        in a bimanual coordination task.
        
        Args:
            targets_left: Left-hand target positions of shape [batch, 2].
            targets_right: Right-hand target positions of shape [batch, 2].
        """
        if targets_left is not None:
            self.current_targets_left = targets_left
        if targets_right is not None:
            self.current_targets_right = targets_right
    
    def _compute_center_joint_angles(self):
        """Return joint angles that place an effector at its start position."""
        shoulder_angle = np.deg2rad(45)
        elbow_angle = np.deg2rad(90)
        return torch.tensor([[shoulder_angle, elbow_angle]], dtype=torch.float32)
    
    def reset(self, batch_size=1, options=None):
        """
        Reset both effectors and sample mirrored reach targets.
        
        Args:
            batch_size: Number of simulated trials.
            options: Reserved environment reset options.
            
        Returns:
            Observation tensor and task state dictionary.
        """
        # Begin both arms at their central start posture.
        obs_left, info_left = self._env_left.reset(batch_size=batch_size)
        obs_right, info_right = self._env_right.reset(batch_size=batch_size)
        
        # Express endpoints in the common workspace.
        start_local_left = info_left['states']['cartesian'][:, :2]
        start_local_right = info_right['states']['cartesian'][:, :2]
        
        self.start_pos_left = self.bimanual_arms.transform_left_to_world(start_local_left).to(self.device)
        self.start_pos_right = self.bimanual_arms.transform_right_to_world(start_local_right).to(self.device)
        
        # Random direction sampling provides the eight-direction reach set.
        target_indices = torch.randint(0, self.n_targets, (batch_size,), device=self.device)
        target_angles_device = self.target_angles.to(self.device)
        target_angles_batch = target_angles_device[target_indices]
        
        # Reaching targets form a mirrored bimanual pair.
        angles_right = target_angles_batch
        angles_left = np.pi - target_angles_batch
        
        # Convert the sampled direction into Cartesian target offsets.
        delta_x_left = self.reach_radius * torch.cos(angles_left)
        delta_y_left = self.reach_radius * torch.sin(angles_left)
        delta_x_right = self.reach_radius * torch.cos(angles_right)
        delta_y_right = self.reach_radius * torch.sin(angles_right)
        
        self.targets_left = self.start_pos_left + torch.stack([delta_x_left, delta_y_left], dim=-1).to(self.device)
        self.targets_right = self.start_pos_right + torch.stack([delta_x_right, delta_y_right], dim=-1).to(self.device)
        
        # Use the sampled pair until a caller specifies alternative targets.
        self.current_targets_left = self.targets_left.clone().to(self.device)
        self.current_targets_right = self.targets_right.clone().to(self.device)
        
        obs = self._get_bimanual_obs(obs_left.to(self.device), obs_right.to(self.device), info_left, info_right)
        
        info = {
            'states_left': info_left['states'],
            'states_right': info_right['states'],
            'targets_left': self.targets_left,
            'targets_right': self.targets_right,
            'current_targets_left': self.current_targets_left,
            'current_targets_right': self.current_targets_right,
            'start_pos_left': self.start_pos_left,
            'start_pos_right': self.start_pos_right,
            'pos_world_left': self.start_pos_left,
            'pos_world_right': self.start_pos_right,
        }
        
        return obs, info
    
    def step(self, action):
        """
        Advance both effectors by one control step.
        
        Args:
            action: Muscle activations of shape [batch, 12], ordered as six
                left-arm commands followed by six right-arm commands.
                   
        Returns:
            obs, reward, terminated, truncated, info
        """
        batch_size = action.shape[0]
        
        # Split the combined motor command across the two effectors.
        action_left = action[:, :6]
        action_right = action[:, 6:]
        
        obs_left, reward_left, term_left, trunc_left, info_left = self._env_left.step(action_left)
        obs_right, reward_right, term_right, trunc_right, info_right = self._env_right.step(action_right)
        
        # Express endpoint positions in the shared workspace.
        pos_local_left = info_left['states']['cartesian'][:, :2]
        pos_local_right = info_right['states']['cartesian'][:, :2]
        pos_world_left = self.bimanual_arms.transform_left_to_world(pos_local_left).to(self.device)
        pos_world_right = self.bimanual_arms.transform_right_to_world(pos_local_right).to(self.device)
        
        # Error follows the currently configured targets.
        error_left = torch.norm(pos_world_left - self.current_targets_left, dim=-1)
        error_right = torch.norm(pos_world_right - self.current_targets_right, dim=-1)
        
        obs = self._get_bimanual_obs(obs_left.to(self.device), obs_right.to(self.device), info_left, info_right)
        
        # MotorNet may omit rewards, so task rewards default to zero.
        if reward_left is None:
            reward_left = torch.zeros(batch_size, device=self.device)
        if reward_right is None:
            reward_right = torch.zeros(batch_size, device=self.device)
        reward = reward_left + reward_right
        
        terminated = term_left | term_right
        truncated = trunc_left | trunc_right
        
        info = {
            'states_left': info_left['states'],
            'states_right': info_right['states'],
            'targets_left': self.targets_left,
            'targets_right': self.targets_right,
            'current_targets_left': self.current_targets_left,
            'current_targets_right': self.current_targets_right,
            'error_left': error_left,
            'error_right': error_right,
            'error_total': (error_left + error_right) / 2,
            'pos_world_left': pos_world_left,
            'pos_world_right': pos_world_right,
        }
        
        return obs, reward, terminated, truncated, info
    
    def _get_bimanual_obs(self, obs_left, obs_right, info_left, info_right):
        """
        Construct the 46-dimensional bimanual reach observation.

        Each arm supplies MotorNet sensory input and five target-relative
        features: displacement, direction and distance. Four shared features
        describe inter-hand distance, relative position and target symmetry.
        """
        pos_local_left = info_left['states']['cartesian'][:, :2]
        pos_local_right = info_right['states']['cartesian'][:, :2]
        pos_world_left = self.bimanual_arms.transform_left_to_world(pos_local_left).to(self.device)
        pos_world_right = self.bimanual_arms.transform_right_to_world(pos_local_right).to(self.device)
        
        # Target features reflect the currently configured targets.
        if self.current_targets_left is not None:
            relative_pos_left = self.current_targets_left - pos_world_left
            distance_left = torch.norm(relative_pos_left, dim=-1, keepdim=True)
            direction_left = relative_pos_left / (distance_left + 1e-8)
            target_info_left = torch.cat([relative_pos_left, direction_left, distance_left], dim=-1)
        else:
            target_info_left = torch.zeros(obs_left.shape[0], 5, device=self.device)
        
        if self.current_targets_right is not None:
            relative_pos_right = self.current_targets_right - pos_world_right
            distance_right = torch.norm(relative_pos_right, dim=-1, keepdim=True)
            direction_right = relative_pos_right / (distance_right + 1e-8)
            target_info_right = torch.cat([relative_pos_right, direction_right, distance_right], dim=-1)
        else:
            target_info_right = torch.zeros(obs_right.shape[0], 5, device=self.device)
        
        obs_left_full = torch.cat([obs_left.to(self.device), target_info_left], dim=-1)
        obs_right_full = torch.cat([obs_right.to(self.device), target_info_right], dim=-1)
        
        # Shared features provide the controller with bimanual geometry.
        hand_distance = torch.norm(pos_world_right - pos_world_left, dim=-1, keepdim=True)
        relative_hand_pos = pos_world_right - pos_world_left
        
        # Symmetry is zero for mirror-equivalent current targets.
        if self.current_targets_left is not None and self.current_targets_right is not None:
            target_midpoint = (self.current_targets_left + self.current_targets_right) / 2
            symmetry_indicator = torch.norm(target_midpoint - (self.start_pos_left.to(self.device) + self.start_pos_right.to(self.device)) / 2, 
                                           dim=-1, keepdim=True) / (self.reach_radius + 1e-8)
        else:
            symmetry_indicator = torch.zeros(obs_left.shape[0], 1, device=self.device)
        
        coordination_info = torch.cat([hand_distance, relative_hand_pos, symmetry_indicator], dim=-1)
        
        obs = torch.cat([obs_left_full, obs_right_full, coordination_info], dim=-1)
        
        # Fail early if upstream MotorNet observation dimensions change.
        assert obs.shape[-1] == self.obs_dim_total, (
            f"Obs dim mismatch: got {obs.shape[-1]}, expected {self.obs_dim_total}. "
            f"Check MotorNet base_obs dim or target_info calculation."
        )
        
        return obs
    
    def get_task_info(self):
        """Return task dimensions and target geometry."""
        return {
            'reach_radius': self.reach_radius,
            'n_targets': self.n_targets,
            'obs_dim': self.obs_dim_total,
            'action_dim': self.action_dim,
        }


class _SingleArmEnvWrapper(motornet.environment.Environment):
    """
    Minimal MotorNet environment wrapper for one arm effector.

    The bimanual tasks coordinate two instances and can pass Cartesian loads
    to each physical arm independently.
    """
    def __init__(self, effector, q_init, device='cpu'):
        """Create a single-effector environment on the requested device."""
        self._device = device
        super().__init__(effector=effector, q_init=q_init)
        self.to(device)

    def reset(self, batch_size=1, options=None):
        """Reset one arm for a batch of trials."""
        opts = {} if options is None else options.copy()
        opts['batch_size'] = batch_size

        if self.q_init is not None and not torch.is_tensor(self.q_init):
            opts['joint_state'] = torch.tensor(self.q_init, dtype=torch.float32)

        obs, info = super().reset(seed=None, options=opts)
        return obs, info

    def step(self, action, endpoint_load=None):
        """
        Advance one effector with optional endpoint loading.

        Args:
            action: Muscle activation signal of shape [batch, n_muscles].
            endpoint_load: Optional Cartesian force of shape [batch, 2].

        Returns:
            MotorNet observation, reward, termination flags and state details.
        """
        if endpoint_load is not None:
            return super().step(action, endpoint_load=endpoint_load)
        else:
            return super().step(action)


# ===== Bimanual postural-holding task =====
class BimanualPosturalHolding:
    """
    Bimanual postural-holding environment under stochastic endpoint loads.

    Both hands initially hold their starting positions. Target positions can
    be set independently, and endpoint loads can be applied independently to
    either hand or to both hands through a perturbation mask.
    """

    def __init__(
        self,
        bimanual_arms=None,
        device='cpu',
        # Holding-task parameters.
        hold_duration_ms=400,
        external_force_std=0.5,
        # Simulator parameter.
        timestep=0.01,
    ):
        """
        Initialise the holding environment and perturbation process.

        Args:
            bimanual_arms: Shared bimanual geometry.
            device: Torch device used for environment tensors.
            hold_duration_ms: Duration of a holding episode in milliseconds.
            external_force_std: Standard deviation of endpoint force in N.
            timestep: Simulator time step in seconds.
        """
        self._device = device
        self.hold_duration_ms = hold_duration_ms
        self.external_force_std = external_force_std
        self.timestep = timestep

        if bimanual_arms is None:
            bimanual_arms = BimanualArms(timestep=timestep)
        self.bimanual_arms = bimanual_arms

        self.effector_left = bimanual_arms.get_effector_left()
        self.effector_right = bimanual_arms.get_effector_right()

        # Convert task duration into simulator steps.
        self.hold_steps = int(hold_duration_ms / 1000.0 / timestep)

        # MotorNet evolves one arm per environment instance.
        self._env_left = _SingleArmEnvWrapper(
            self.effector_left,
            self._compute_center_joint_angles(),
            device=device
        )
        self._env_right = _SingleArmEnvWrapper(
            self.effector_right,
            self._compute_center_joint_angles(),
            device=device
        )

        # Keep targets and endpoint histories for hold-phase measurements.
        self.targets_left = None
        self.targets_right = None
        self.start_pos_left = None
        self.start_pos_right = None
        self.current_step = 0
        self.position_history_left = []
        self.position_history_right = []

        # Each arm adds a hold indicator to the 21 reach-style features.
        self.obs_dim_per_arm = 22
        self.obs_dim_coordination = 4
        self.obs_dim_total = self.obs_dim_per_arm * 2 + self.obs_dim_coordination

        # The action activates six muscles for each arm.
        self.action_dim = 12

    @property
    def device(self):
        """Return the Torch device used for task tensors."""
        return self._device

    @property
    def dt(self):
        """Return the simulator time step in seconds."""
        return self.timestep

    def _compute_center_joint_angles(self):
        """Return joint angles that place an effector at its start position."""
        shoulder_angle = np.deg2rad(45)
        elbow_angle = np.deg2rad(90)
        return torch.tensor([[shoulder_angle, elbow_angle]], dtype=torch.float32)

    def set_current_targets(self, targets_left=None, targets_right=None):
        """
        Set holding targets used in observations and position error.

        Left and right targets can be specified independently to represent
        unilateral stabilisation or a shared bimanual holding objective.

        Args:
            targets_left: Left-hand target positions of shape [batch, 2].
            targets_right: Right-hand target positions of shape [batch, 2].
        """
        if targets_left is not None:
            self.current_targets_left = targets_left
        if targets_right is not None:
            self.current_targets_right = targets_right

    def reset(self, batch_size=1, options=None):
        """
        Reset both effectors with targets at their starting positions.

        Returns:
            Observation tensor and task state dictionary.
        """
        # Begin both arms at their central start posture.
        obs_left, info_left = self._env_left.reset(batch_size=batch_size)
        obs_right, info_right = self._env_right.reset(batch_size=batch_size)

        # Express endpoints in the common workspace.
        start_local_left = info_left['states']['cartesian'][:, :2]
        start_local_right = info_right['states']['cartesian'][:, :2]

        self.start_pos_left = self.bimanual_arms.transform_left_to_world(start_local_left).to(self.device)
        self.start_pos_right = self.bimanual_arms.transform_right_to_world(start_local_right).to(self.device)

        # The holding objective stabilises each hand at its start position.
        self.targets_left = self.start_pos_left.clone()
        self.targets_right = self.start_pos_right.clone()

        self.current_targets_left = self.targets_left.clone()
        self.current_targets_right = self.targets_right.clone()

        # Clear the trajectory used to measure position variance.
        self.current_step = 0
        self.position_history_left = []
        self.position_history_right = []

        obs = self._get_bimanual_obs(obs_left.to(self.device), obs_right.to(self.device),
                                     info_left, info_right)

        info = {
            'states_left': info_left['states'],
            'states_right': info_right['states'],
            'targets_left': self.targets_left,
            'targets_right': self.targets_right,
            'current_targets_left': self.current_targets_left,
            'current_targets_right': self.current_targets_right,
            'start_pos_left': self.start_pos_left,
            'start_pos_right': self.start_pos_right,
            'pos_world_left': self.start_pos_left,
            'pos_world_right': self.start_pos_right,
        }

        return obs, info

    def step(self, action, perturbation_mask=None):
        """
        Advance both arms under optional selective endpoint perturbation.

        Args:
            action: Muscle activations of shape [batch, 12], ordered as six
                left-arm commands followed by six right-arm commands.
            perturbation_mask: Optional [batch, 2] selector for left and
                right endpoint loads.

        Returns:
            obs, reward, terminated, truncated, info
        """
        batch_size = action.shape[0]
        self.current_step += 1

        # Split the combined motor command across the two effectors.
        action_left = action[:, :6]
        action_right = action[:, 6:]

        # Sample independent Gaussian endpoint forces for both arms.
        if self.external_force_std > 0:
            external_force_left = torch.randn(batch_size, 2, device=self.device) * self.external_force_std
            external_force_right = torch.randn(batch_size, 2, device=self.device) * self.external_force_std
        else:
            external_force_left = torch.zeros(batch_size, 2, device=self.device)
            external_force_right = torch.zeros(batch_size, 2, device=self.device)

        if perturbation_mask is not None:
            mask_left = perturbation_mask[:, 0].unsqueeze(-1)
            mask_right = perturbation_mask[:, 1].unsqueeze(-1)
            external_force_left = external_force_left * mask_left
            external_force_right = external_force_right * mask_right

        # Send the selected Cartesian loads to the MotorNet physics engine.
        obs_left, reward_left, term_left, trunc_left, info_left = self._env_left.step(
            action_left, endpoint_load=external_force_left
        )
        obs_right, reward_right, term_right, trunc_right, info_right = self._env_right.step(
            action_right, endpoint_load=external_force_right
        )

        # Express endpoint positions in the shared workspace.
        pos_local_left = info_left['states']['cartesian'][:, :2]
        pos_local_right = info_right['states']['cartesian'][:, :2]
        pos_world_left = self.bimanual_arms.transform_left_to_world(pos_local_left).to(self.device)
        pos_world_right = self.bimanual_arms.transform_right_to_world(pos_local_right).to(self.device)

        # Store positions for the hold-variance diagnostic.
        self.position_history_left.append(pos_world_left.detach().clone())
        self.position_history_right.append(pos_world_right.detach().clone())

        # Holding error measures displacement from the current targets.
        error_left = torch.norm(pos_world_left - self.current_targets_left, dim=-1)
        error_right = torch.norm(pos_world_right - self.current_targets_right, dim=-1)

        variance_left = self._compute_position_variance(self.position_history_left)
        variance_right = self._compute_position_variance(self.position_history_right)

        obs = self._get_bimanual_obs(obs_left.to(self.device), obs_right.to(self.device),
                                     info_left, info_right)

        # MotorNet may omit rewards, so task rewards default to zero.
        if reward_left is None:
            reward_left = torch.zeros(batch_size, device=self.device)
        if reward_right is None:
            reward_right = torch.zeros(batch_size, device=self.device)
        reward = reward_left + reward_right

        # Holding duration defines the task termination horizon.
        if self.current_step >= self.hold_steps:
            terminated = torch.ones(batch_size, dtype=torch.bool, device=self.device)
        else:
            terminated = term_left | term_right

        truncated = trunc_left | trunc_right

        info = {
            'states_left': info_left['states'],
            'states_right': info_right['states'],
            'targets_left': self.targets_left,
            'targets_right': self.targets_right,
            'current_targets_left': self.current_targets_left,
            'current_targets_right': self.current_targets_right,
            'error_left': error_left,
            'error_right': error_right,
            'error_total': (error_left + error_right) / 2,
            'pos_world_left': pos_world_left,
            'pos_world_right': pos_world_right,
            'external_force_left': external_force_left,
            'external_force_right': external_force_right,
            'position_variance_left': variance_left,
            'position_variance_right': variance_right,
            'position_variance_total': (variance_left + variance_right) / 2,
        }

        return obs, reward, terminated, truncated, info

    def _compute_position_variance(self, position_history):
        """Return mean endpoint-position variance over an observed hold."""
        if len(position_history) < 2:
            return torch.tensor(0.0, device=self.device)

        positions = torch.stack(position_history, dim=0)
        variance = positions.var(dim=0).sum(dim=-1).mean()
        return variance

    def _get_bimanual_obs(self, obs_left, obs_right, info_left, info_right):
        """
        Construct the 48-dimensional bimanual holding observation.

        Each arm supplies 16 MotorNet sensor values, five target-relative
        values and one holding-phase indicator. Four shared features represent
        inter-hand distance, relative position and midpoint displacement.
        """
        pos_local_left = info_left['states']['cartesian'][:, :2]
        pos_local_right = info_right['states']['cartesian'][:, :2]
        pos_world_left = self.bimanual_arms.transform_left_to_world(pos_local_left).to(self.device)
        pos_world_right = self.bimanual_arms.transform_right_to_world(pos_local_right).to(self.device)

        # Target-relative features describe deviations from the held posture.
        if self.current_targets_left is not None:
            relative_pos_left = self.current_targets_left - pos_world_left
            distance_left = torch.norm(relative_pos_left, dim=-1, keepdim=True)
            direction_left = relative_pos_left / (distance_left + 1e-8)
            target_info_left = torch.cat([relative_pos_left, direction_left, distance_left], dim=-1)
        else:
            target_info_left = torch.zeros(obs_left.shape[0], 5, device=self.device)

        if self.current_targets_right is not None:
            relative_pos_right = self.current_targets_right - pos_world_right
            distance_right = torch.norm(relative_pos_right, dim=-1, keepdim=True)
            direction_right = relative_pos_right / (distance_right + 1e-8)
            target_info_right = torch.cat([relative_pos_right, direction_right, distance_right], dim=-1)
        else:
            target_info_right = torch.zeros(obs_right.shape[0], 5, device=self.device)

        # This task is observed as holding at every rollout time step.
        hold_indicator = torch.ones(obs_left.shape[0], 1, device=self.device)

        obs_left_full = torch.cat([obs_left.to(self.device), target_info_left, hold_indicator], dim=-1)
        obs_right_full = torch.cat([obs_right.to(self.device), target_info_right, hold_indicator], dim=-1)

        # Shared features provide the controller with bimanual geometry.
        hand_distance = torch.norm(pos_world_right - pos_world_left, dim=-1, keepdim=True)
        relative_hand_pos = pos_world_right - pos_world_left

        # Midpoint displacement records coordinated drift from the targets.
        if self.current_targets_left is not None and self.current_targets_right is not None:
            target_midpoint = (self.current_targets_left + self.current_targets_right) / 2
            hand_midpoint = (pos_world_left + pos_world_right) / 2
            symmetry_indicator = torch.norm(hand_midpoint - target_midpoint,
                                           dim=-1, keepdim=True)
        else:
            symmetry_indicator = torch.zeros(obs_left.shape[0], 1, device=self.device)

        coordination_info = torch.cat([hand_distance, relative_hand_pos, symmetry_indicator], dim=-1)

        obs = torch.cat([obs_left_full, obs_right_full, coordination_info], dim=-1)

        # Fail early if upstream MotorNet observation dimensions change.
        assert obs.shape[-1] == self.obs_dim_total, (
            f"Obs dim mismatch: got {obs.shape[-1]}, expected {self.obs_dim_total}"
        )

        return obs

    def get_task_info(self):
        """Return task dimensions and perturbation settings."""
        return {
            'hold_duration_ms': self.hold_duration_ms,
            'external_force_std': self.external_force_std,
            'obs_dim': self.obs_dim_total,
            'action_dim': self.action_dim,
        }
