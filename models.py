import torch
import torch.nn as nn


class MultiplicativeNoiseLayer(nn.Module):
    """
    Apply signal-dependent Gaussian noise to muscle activations.

    The noisy command is ``u * (1 + k * epsilon)`` with standard normal
    ``epsilon`` and is clipped to the valid activation range ``[0, 1]``.
    """
    def __init__(self, noise_gain=0.0):
        """Store the gain used for signal-dependent action noise."""
        super().__init__()
        self.noise_gain = noise_gain

    def forward(self, u):
        """Return noisy muscle activations with the configured gain."""
        if self.noise_gain <= 1e-9:
            return u
        
        epsilon = torch.randn_like(u)
        noisy_u = u * (1.0 + self.noise_gain * epsilon)
        return torch.clamp(noisy_u, 0.0, 1.0)


class DelayBuffer:
    """
    Store recurrent states for delayed interhemispheric communication.

    A circular buffer persists across calls within an episode. After a state
    is pushed, ``get_delayed`` returns the state requested by the configured
    communication delay.
    """
    def __init__(self, delay_steps, hidden_size, device):
        """Create storage for a delayed hidden state trajectory."""
        self.delay_steps = delay_steps
        self.hidden_size = hidden_size
        self.device = device
        self.batch_size = None  # Set when an episode begins.
        self.buffer = None
        self.write_ptr = 0
        
        # Include the current state so a delayed read can index t - delta.
        self.buf_size = delay_steps + 1 if delay_steps > 0 else 0
    
    def reset(self, batch_size):
        """Initialise the circular buffer for one episode batch."""
        self.batch_size = batch_size
        self.write_ptr = 0
        if self.delay_steps > 0:
            self.buffer = torch.zeros(batch_size, self.buf_size, self.hidden_size).to(self.device)
    
    def push(self, state):
        """Store the current recurrent state in the circular buffer."""
        if self.delay_steps == 0:
            return

        self.buffer[:, self.write_ptr, :] = state
        
        self.write_ptr = (self.write_ptr + 1) % self.buf_size

    def get_delayed(self, current_state=None):
        """
        Return the state at ``t - delta`` for the receiving hemisphere.

        With zero communication delay, the supplied current state is used.
        """
        if self.delay_steps == 0:
            return current_state
        
        # write_ptr identifies the next write location after the current push.
        read_ptr = (self.write_ptr - 1 - self.delay_steps) % self.buf_size
        return self.buffer[:, read_ptr, :]

class BilateralNetwork(nn.Module):
    """
    Two-module recurrent controller used by Bilateral w/ CC and Bilateral w/o CC.

    Each hemisphere is represented by a GRU cell. In the connected model,
    learned corpus-callosum projections carry delayed hidden-state signals
    between hemispheres. The two readouts contribute to a shared 12-muscle
    action, which permits the contribution-based contralaterality index.
    """
    def __init__(self, input_dim, output_dim, hidden_size,
                 conduction_delay_steps=0,
                 noise_gain=0.0,
                 ensemble=False,
                 device='cpu'):
        super().__init__()

        self.hidden_size = hidden_size
        self.output_dim = output_dim
        self.delay_steps = conduction_delay_steps
        self.ensemble = ensemble
        self.device = device

        # Each GRU receives sensory input and a hidden-sized cross input.
        gru_input_size = input_dim + hidden_size

        self.gru_left = nn.GRUCell(input_size=gru_input_size, hidden_size=hidden_size)
        self.gru_right = nn.GRUCell(input_size=gru_input_size, hidden_size=hidden_size)

        # Bilateral w/o CC has separate modules with no CC projection.
        if not ensemble:
            self.w_l2r = nn.Linear(hidden_size, hidden_size, bias=False)
            self.w_r2l = nn.Linear(hidden_size, hidden_size, bias=False)

        # Separate bias-free readouts expose each module's motor contribution.
        self.readout_l = nn.Linear(hidden_size, output_dim, bias=False)
        self.readout_r = nn.Linear(hidden_size, output_dim, bias=False)
        self.shared_bias = nn.Parameter(torch.zeros(output_dim))

        # Convert combined motor logits into bounded, noisy muscle commands.
        self.sigmoid = nn.Sigmoid()
        self.noise_layer = MultiplicativeNoiseLayer(noise_gain=noise_gain)

        # Delay buffers preserve interhemispheric history within an episode.
        self.buffer_l = DelayBuffer(conduction_delay_steps, hidden_size, device)
        self.buffer_r = DelayBuffer(conduction_delay_steps, hidden_size, device)

        self.reset_parameters()
    
    def reset_buffers(self, batch_size):
        """
        Reset interhemispheric delay state at the start of an episode.

        Rollout code must call this method before the first forward pass.
        """
        self.buffer_l.reset(batch_size)
        self.buffer_r.reset(batch_size)

    def reset_parameters(self):
        """Initialise recurrent, callosal and readout weights."""
        # Xavier initialisation is used for recurrent and readout weights.
        for name, param in self.named_parameters():
            if 'gru' in name and 'weight' in name:
                nn.init.xavier_uniform_(param)
        
        # Callosal connections start near zero to permit learned organisation.
        if not self.ensemble:
            nn.init.normal_(self.w_l2r.weight, mean=0.0, std=0.01)
            nn.init.normal_(self.w_r2l.weight, mean=0.0, std=0.01)

        nn.init.xavier_uniform_(self.readout_l.weight)
        nn.init.xavier_uniform_(self.readout_r.weight)
        nn.init.constant_(self.shared_bias, 0.1)

    def forward(self, inputs, hidden_state=None, lesion_mask=None):
        """
        Args:
            inputs: [batch, time, input_dim]
            hidden_state: (h_l, h_r) tuple. If None, zeros.
            lesion_mask: ``{'left': 0.0, 'right': 1.0}``, where each side's
                communication and motor-output contribution are masked together.
        Returns:
            outputs: [batch, time, output_dim]
            hidden_states: (h_l_stack, h_r_stack)
            contributions: (c_l_stack, c_r_stack), used to compute CI
        """
        batch_size, time_steps, _ = inputs.shape

        # A lesion acts on both outgoing communication and motor contribution.
        if lesion_mask is None:
            cc_mask_l, cc_mask_r = 1.0, 1.0
            ro_mask_l, ro_mask_r = 1.0, 1.0
        else:
            # A lesion removes the selected side's communication and readout.
            cc_mask_l = ro_mask_l = lesion_mask.get('left', 1.0)
            cc_mask_r = ro_mask_r = lesion_mask.get('right', 1.0)
        
        # Hidden states initialise to rest for each independent rollout.
        if hidden_state is None:
            h_l = torch.zeros(batch_size, self.hidden_size).to(self.device)
            h_r = torch.zeros(batch_size, self.hidden_size).to(self.device)
        else:
            h_l, h_r = hidden_state

        # The rollout initialises these persistent buffers before forwarding.
        buffer_l = self.buffer_l
        buffer_r = self.buffer_r

        # Keep complete trajectories for metrics and recurrent propagation.
        outputs_list = []
        h_l_list = []
        h_r_list = []
        c_l_list = []  # Left-module action contribution.
        c_r_list = []  # Right-module action contribution.

        # Advance the recurrent controller one simulator step at a time.
        for t in range(time_steps):
            x_t = inputs[:, t, :] 
            
            # Retrieve the source states available through the communication lag.
            delayed_h_l = buffer_l.get_delayed(current_state=h_l)
            delayed_h_r = buffer_r.get_delayed(current_state=h_r)
            
            # Bilateral w/o CC receives zero cross-module signals.
            if self.ensemble:
                cross_input_to_r = torch.zeros(batch_size, self.hidden_size).to(self.device)
                cross_input_to_l = torch.zeros(batch_size, self.hidden_size).to(self.device)
            else:
                if delayed_h_l is not None:
                    cross_input_to_r = self.w_l2r(delayed_h_l * cc_mask_l)
                else:
                    cross_input_to_r = torch.zeros(batch_size, self.hidden_size).to(self.device)

                if delayed_h_r is not None:
                    cross_input_to_l = self.w_r2l(delayed_h_r * cc_mask_r)
                else:
                    cross_input_to_l = torch.zeros(batch_size, self.hidden_size).to(self.device)
            
            # Each module updates from shared sensory input and incoming signal.
            in_l = torch.cat([x_t, cross_input_to_l], dim=-1)
            in_r = torch.cat([x_t, cross_input_to_r], dim=-1)

            h_l = self.gru_left(in_l, h_l)
            h_r = self.gru_right(in_r, h_r)
            
            # Save the newly computed source state for future delayed reads.
            if self.delay_steps > 0:
                buffer_l.push(h_l)
                buffer_r.push(h_r)

            # Sum hemisphere-specific motor contributions before activation.
            # c_l and c_r exclude bias and define the CI measurement.
            c_l = self.readout_l(h_l * ro_mask_l)
            c_r = self.readout_r(h_r * ro_mask_r)
            
            raw_out = c_l + c_r + self.shared_bias
            activation = self.sigmoid(raw_out)
            noisy_activation = self.noise_layer(activation)

            outputs_list.append(noisy_activation)
            h_l_list.append(h_l)
            h_r_list.append(h_r)
            c_l_list.append(c_l)  # Contributions before noise define CI.
            c_r_list.append(c_r)

        # Restore the [batch, time, feature] convention used by callers.
        outputs = torch.stack(outputs_list, dim=1)
        h_l_stack = torch.stack(h_l_list, dim=1)
        h_r_stack = torch.stack(h_r_list, dim=1)
        c_l_stack = torch.stack(c_l_list, dim=1)
        c_r_stack = torch.stack(c_r_list, dim=1)

        return outputs, (h_l_stack, h_r_stack), (c_l_stack, c_r_stack)


class UnilateralNetwork(nn.Module):
    """
    Single-module recurrent controller used as the monolithic baseline.

    A single GRU receives sensory observations and drives all muscle outputs.
    Its return structure matches the bilateral controller so the same training
    and evaluation routines can evaluate either model family.
    """

    def __init__(self, input_dim, output_dim, hidden_size=128,
                 noise_gain=0.0, device='cpu',
                 # Accepted so model construction follows one shared interface.
                 conduction_delay_steps=0):
        """Construct the single-module baseline controller."""
        super().__init__()

        self.hidden_size = hidden_size
        self.output_dim  = output_dim
        self.device      = device

        # This controller receives sensory observations directly.
        self.gru = nn.GRUCell(input_size=input_dim, hidden_size=hidden_size)

        # The readout produces muscle logits with an independently stored bias.
        self.readout = nn.Linear(hidden_size, output_dim, bias=False)
        self.bias    = nn.Parameter(torch.zeros(output_dim))

        # Use the action transformation applied to all controller families.
        self.sigmoid     = nn.Sigmoid()
        self.noise_layer = MultiplicativeNoiseLayer(noise_gain=noise_gain)

        self.reset_parameters()

    def reset_buffers(self, batch_size):
        """Accept episode resets through the shared controller interface."""
        pass

    def reset_parameters(self):
        """Initialise recurrent and readout weights."""
        for name, param in self.named_parameters():
            if 'gru' in name and 'weight' in name:
                nn.init.xavier_uniform_(param)
        nn.init.xavier_uniform_(self.readout.weight)
        nn.init.constant_(self.bias, 0.1)

    def forward(self, inputs, hidden_state=None, lesion_mask=None):
        """
        Args:
            inputs: [batch, time, input_dim]
            hidden_state: Optional shared-interface tuple ``(h, _)``.
            lesion_mask: Accepted through the shared controller interface.

        Returns:
            outputs: [batch, time, output_dim]
            hidden_states: Repeated state pair in bilateral-compatible form.
            contributions: Repeated contribution pair in compatible form.
        """
        batch_size, time_steps, _ = inputs.shape

        # Use the first state slot exposed by the shared model interface.
        if hidden_state is None:
            h = torch.zeros(batch_size, self.hidden_size, device=self.device)
        else:
            h = hidden_state[0]

        outputs_list = []
        h_list       = []
        c_list       = []

        for t in range(time_steps):
            x_t = inputs[:, t, :]

            h = self.gru(x_t, h)

            c        = self.readout(h)
            raw_out  = c + self.bias
            act      = self.sigmoid(raw_out)
            noisy    = self.noise_layer(act)

            outputs_list.append(noisy)
            h_list.append(h)
            c_list.append(c)

        outputs = torch.stack(outputs_list, dim=1)
        h_stack = torch.stack(h_list,       dim=1)
        c_stack = torch.stack(c_list,       dim=1)

        # Repeat tensors so evaluation can use one controller return contract.
        return outputs, (h_stack, h_stack), (c_stack, c_stack)
