from typing import Any, Callable, Optional, Sequence

import distrax
import flax.linen as nn
import jax.numpy as jnp
from jax.lax import scan


def default_init(scale=1.0):
    """Default kernel initializer."""
    return nn.initializers.variance_scaling(scale, 'fan_avg', 'uniform')


def ensemblize(cls, num_qs, in_axes=None, out_axes=0, **kwargs):
    """Ensemblize a module."""
    return nn.vmap(
        cls,
        variable_axes={'params': 0, 'intermediates': 0},
        split_rngs={'params': True},
        in_axes=in_axes,
        out_axes=out_axes,
        axis_size=num_qs,
        **kwargs,
    )


class Identity(nn.Module):
    """Identity layer."""

    def __call__(self, x):
        return x


class MLP(nn.Module):
    """Multi-layer perceptron.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        activations: Activation function.
        activate_final: Whether to apply activation to the final layer.
        kernel_init: Kernel initializer.
        layer_norm: Whether to apply layer normalization.
    """

    hidden_dims: Sequence[int]
    activations: Any = nn.gelu
    activate_final: bool = False
    kernel_init: Any = default_init()
    layer_norm: bool = False
    use_zero_output: bool = False

    @nn.compact
    def __call__(self, x):
        for i, size in enumerate(self.hidden_dims):
            kernel_init = (
                self.kernel_init
                if not self.use_zero_output or i != len(self.hidden_dims) - 1
                else nn.initializers.zeros
            )
            x = nn.Dense(size, kernel_init=kernel_init)(x)
            if i + 1 < len(self.hidden_dims) or self.activate_final:
                x = self.activations(x)
                if self.layer_norm:
                    x = nn.LayerNorm()(x)
            if i == len(self.hidden_dims) - 2:
                self.sow('intermediates', 'feature', x)
        return x


class LogParam(nn.Module):
    """Scalar parameter module with log scale."""

    init_value: float = 1.0

    @nn.compact
    def __call__(self):
        log_value = self.param('log_value', init_fn=lambda key: jnp.full((), jnp.log(self.init_value)))
        return jnp.exp(log_value)


class TransformedWithMode(distrax.Transformed):
    """Transformed distribution with mode calculation."""

    def mode(self):
        return self.bijector.forward(self.distribution.mode())


class Actor(nn.Module):
    """Gaussian actor network.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        action_dim: Action dimension.
        layer_norm: Whether to apply layer normalization.
        log_std_min: Minimum value of log standard deviation.
        log_std_max: Maximum value of log standard deviation.
        tanh_squash: Whether to squash the action with tanh.
        state_dependent_std: Whether to use state-dependent standard deviation.
        const_std: Whether to use constant standard deviation.
        final_fc_init_scale: Initial scale of the final fully-connected layer.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    action_dim: int
    layer_norm: bool = False
    log_std_min: Optional[float] = -5
    log_std_max: Optional[float] = 2
    tanh_squash: bool = False
    state_dependent_std: bool = False
    const_std: bool = True
    final_fc_init_scale: float = 1e-2
    encoder: nn.Module = None

    def setup(self):
        self.actor_net = MLP(self.hidden_dims, activate_final=True, layer_norm=self.layer_norm)
        self.mean_net = nn.Dense(self.action_dim, kernel_init=default_init(self.final_fc_init_scale))
        if self.state_dependent_std:
            self.log_std_net = nn.Dense(self.action_dim, kernel_init=default_init(self.final_fc_init_scale))
        else:
            if not self.const_std:
                self.log_stds = self.param('log_stds', nn.initializers.zeros, (self.action_dim,))

    def __call__(
        self,
        observations,
        temperature=1.0,
    ):
        """Return action distributions.

        Args:
            observations: Observations.
            temperature: Scaling factor for the standard deviation.
        """
        if self.encoder is not None:
            inputs = self.encoder(observations)
        else:
            inputs = observations
        outputs = self.actor_net(inputs)

        means = self.mean_net(outputs)
        if self.state_dependent_std:
            log_stds = self.log_std_net(outputs)
        else:
            if self.const_std:
                log_stds = jnp.zeros_like(means)
            else:
                log_stds = self.log_stds

        log_stds = jnp.clip(log_stds, self.log_std_min, self.log_std_max)

        distribution = distrax.MultivariateNormalDiag(loc=means, scale_diag=jnp.exp(log_stds) * temperature)
        if self.tanh_squash:
            distribution = TransformedWithMode(distribution, distrax.Block(distrax.Tanh(), ndims=1))

        return distribution


class Value(nn.Module):
    """Value/critic network.

    This module can be used for both value V(s, g) and critic Q(s, a, g) functions.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        layer_norm: Whether to apply layer normalization.
        num_ensembles: Number of ensemble components.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    layer_norm: bool = True
    num_ensembles: int = 2
    encoder: nn.Module = None
    output_dim: int = 1
    use_zero_output: bool = False

    def setup(self):
        mlp_class = MLP
        if self.num_ensembles > 1:
            mlp_class = ensemblize(mlp_class, self.num_ensembles)
        value_net = mlp_class(
            (*self.hidden_dims, self.output_dim),
            activate_final=False,
            layer_norm=self.layer_norm,
            use_zero_output=self.use_zero_output,
        )

        self.value_net = value_net

    def __call__(self, observations, actions=None):
        """Return values or critic values.

        Args:
            observations: Observations.
            actions: Actions (optional).
        """
        if self.encoder is not None:
            inputs = [self.encoder(observations)]
        else:
            inputs = [observations]
        if actions is not None:
            inputs.append(actions)
        inputs = jnp.concatenate(inputs, axis=-1)

        v = self.value_net(inputs)
        if self.output_dim == 1:
            v = v.squeeze(-1)

        return v


class ValueV2(nn.Module):
    """Value/critic network.

    This module can be used for both value V(s, g) and critic Q(s, a, g) functions.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        layer_norm: Whether to apply layer normalization.
        num_ensembles: Number of ensemble components.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    layer_norm: bool = True
    num_ensembles: int = 2
    encoder: nn.Module = None
    action_sequence: int = 2
    use_gru: bool = False

    def setup(self):
        mlp_class = MLP
        head_class = nn.Dense
        rnn_class = nn.RNN

        if self.num_ensembles > 1:
            mlp_class = ensemblize(mlp_class, self.num_ensembles)
            head_class = ensemblize(head_class, self.num_ensembles)
            rnn_class = ensemblize(rnn_class, self.num_ensembles)
        if self.use_gru:
            value_net = mlp_class(self.hidden_dims, activate_final=False, layer_norm=self.layer_norm)
            value_head = head_class(1, kernel_init=default_init())
            gru = rnn_class(nn.GRUCell(self.hidden_dims[-1]))
        else:
            value_net = mlp_class((*self.hidden_dims, 1), activate_final=False, layer_norm=self.layer_norm)
            value_head = None
            gru = None

        self.value_net = value_net
        self.gru = gru
        self.value_head = value_head

    def __call__(self, observations, actions=None):
        """Return values or critic values.

        Args:
            observations: Observations.
            actions: Actions (optional).
        """
        observations = self.encoder(observations) if self.encoder is not None else observations
        B = observations.shape[0]
        H = self.action_sequence
        repeated_obs = jnp.repeat(observations[:, None], H, axis=1)  # (B, H, OD)
        action_sequence_id = jnp.tile(jnp.eye(H)[None, :, :], (B, 1, 1))  # (B, H, H)

        inputs = [repeated_obs, action_sequence_id]

        if actions is not None:
            inputs.append(actions)
        inputs = jnp.concatenate(inputs, axis=-1)

        feat = self.value_net(inputs)
        if self.use_gru:
            feat = self.gru(feat)
            v = self.value_head(feat).squeeze(-1)  # (B, H)
        else:
            v = feat.squeeze(-1)  # (B, H)
        return v


class BRONet(nn.Module):
    hidden_dims: int
    depth: int
    activations: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu
    add_final_layer: bool = True
    output_dim: int = 1
    use_zero_output: bool = False
    default_init: Callable[[jnp.ndarray], jnp.ndarray] = nn.initializers.orthogonal(jnp.sqrt(2))

    def _create_residual_block(self, x: jnp.ndarray) -> jnp.ndarray:
        """Create a residual block with two dense layers."""
        residual = x

        # First layer
        x = nn.Dense(self.hidden_dims, kernel_init=self.default_init)(x)
        x = nn.LayerNorm()(x)
        x = self.activations(x)

        # Second layer
        x = nn.Dense(self.hidden_dims, kernel_init=self.default_init)(x)
        x = nn.LayerNorm()(x)

        # Add residual connection
        return x + residual

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        # Initial layer to project to hidden dimensions
        x = nn.Dense(self.hidden_dims, kernel_init=self.default_init)(x)
        x = nn.LayerNorm()(x)
        x = self.activations(x)

        # Add residual blocks based on depth
        for _ in range(self.depth):
            x = self._create_residual_block(x)

        # Optional final output layer
        if self.add_final_layer:
            x = nn.Dense(
                self.output_dim, kernel_init=self.default_init if not self.use_zero_output else nn.initializers.zeros
            )(x)

        return x


class BROValue(nn.Module):
    """Value/critic network.

    This module can be used for both value V(s, g) and critic Q(s, a, g) functions.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        layer_norm: Whether to apply layer normalization.
        num_ensembles: Number of ensemble components.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    depth: int = 2
    num_ensembles: int = 2
    encoder: nn.Module = None
    output_dim: int = 1
    use_zero_output: bool = False

    def setup(self):
        mlp_class = BRONet
        if self.num_ensembles > 1:
            mlp_class = ensemblize(mlp_class, self.num_ensembles)
        value_net = mlp_class(
            hidden_dims=self.hidden_dims,
            depth=self.depth,
            output_dim=self.output_dim,
            use_zero_output=self.use_zero_output,
        )

        self.value_net = value_net

    def __call__(self, observations, actions=None):
        """Return values or critic values.

        Args:
            observations: Observations.
            actions: Actions (optional).
        """
        if self.encoder is not None:
            inputs = [self.encoder(observations)]
        else:
            inputs = [observations]
        if actions is not None:
            inputs.append(actions)
        inputs = jnp.concatenate(inputs, axis=-1)

        v = self.value_net(inputs)
        if self.output_dim == 1:
            v = v.squeeze(-1)
        return v


class BROResidualHead(nn.Module):
    """Residual head for BROResidualValue."""

    hidden_dims: Sequence[int]
    depth: int = 2
    output_dim: int = 1
    activations: Callable[[jnp.ndarray], jnp.ndarray] = nn.relu
    default_init: Callable[[jnp.ndarray], jnp.ndarray] = nn.initializers.orthogonal(jnp.sqrt(2))

    def setup(self):
        assert self.output_dim > 1, 'output_dim must be greater than 1 for residual head.'
        self.bro_net = BRONet(
            hidden_dims=self.hidden_dims,
            depth=self.depth,
            activations=self.activations,
            add_final_layer=False,
            output_dim=self.output_dim,
            default_init=self.default_init,
        )
        self.scalar_head = nn.Dense(1, kernel_init=self.default_init)
        self.dist_head = nn.Dense(self.output_dim, kernel_init=self.default_init)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = self.bro_net(x)
        scalar_v = self.scalar_head(x)
        dist_v = self.dist_head(x)
        return scalar_v, dist_v


class BROResidualValue(nn.Module):
    """Value/critic network with residual heads: one for scalar value, and one for distributional value.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        layer_norm: Whether to apply layer normalization.
        num_ensembles: Number of ensemble components.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    depth: int = 2
    num_ensembles: int = 2
    encoder: nn.Module = None
    output_dim: int = 1

    def setup(self):
        mlp_class = BROResidualHead
        if self.num_ensembles > 1:
            mlp_class = ensemblize(mlp_class, self.num_ensembles)
        value_net = mlp_class(hidden_dims=self.hidden_dims, depth=self.depth, output_dim=self.output_dim)

        self.value_net = value_net

    def __call__(self, observations, actions=None):
        """Return values or critic values.

        Args:
            observations: Observations.
            actions: Actions (optional).
        """
        if self.encoder is not None:
            inputs = [self.encoder(observations)]
        else:
            inputs = [observations]
        if actions is not None:
            inputs.append(actions)
        inputs = jnp.concatenate(inputs, axis=-1)

        scalar_v, dist_v = self.value_net(inputs)
        return scalar_v.squeeze(-1), dist_v


class ActorVectorField(nn.Module):
    """Actor vector field network for flow matching.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        action_dim: Action dimension.
        layer_norm: Whether to apply layer normalization.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    action_dim: int
    layer_norm: bool = False
    encoder: nn.Module = None

    def setup(self) -> None:
        self.mlp = MLP((*self.hidden_dims, self.action_dim), activate_final=False, layer_norm=self.layer_norm)

    @nn.compact
    def __call__(self, observations, actions, times=None, is_encoded=False):
        """Return the vectors at the given states, actions, and times (optional).

        Args:
            observations: Observations.
            actions: Actions.
            times: Times (optional).
            is_encoded: Whether the observations are already encoded.
        """
        if not is_encoded and self.encoder is not None:
            observations = self.encoder(observations)
        if times is None:
            inputs = jnp.concatenate([observations, actions], axis=-1)
        else:
            inputs = jnp.concatenate([observations, actions, times], axis=-1)

        v = self.mlp(inputs)

        return v


class GoalConditionedActorVectorField(nn.Module):
    """Actor vector field network for flow matching.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        action_dim: Action dimension.
        layer_norm: Whether to apply layer normalization.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    action_dim: int
    layer_norm: bool = False
    encoder: nn.Module = None

    def setup(self) -> None:
        self.mlp = MLP((*self.hidden_dims, self.action_dim), activate_final=False, layer_norm=self.layer_norm)

    @nn.compact
    def __call__(self, observations, goals=None, actions=None, times=None, is_encoded=False):
        """Return the current vector.

        Args:
            observations: Observations.
            goals: Goals (optional).
            actions: Current actions.
            times: Current times (optional).
            is_encoded: Whether the inputs are already encoded.
        """
        if not is_encoded and self.encoder is not None:
            if goals is None:
                inputs = self.encoder(observations)
            else:
                inputs = self.encoder(observations, goals)
        else:
            if goals is None:
                inputs = observations
            else:
                inputs = jnp.concatenate([observations, goals], axis=-1)
        if times is None:
            inputs = jnp.concatenate([inputs, actions], axis=-1)
        else:
            inputs = jnp.concatenate([inputs, actions, times], axis=-1)

        v = self.mlp(inputs)

        return v


class ActorVectorFieldV2(nn.Module):
    """Actor vector field network for flow matching suitable for action sequence prediction.
    Uses GRU to model temporal relations between observation-action pairs.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        observation_dim: Observation dimension.
        action_dim: Action dimension.
        action_sequence: Number of action steps.
        layer_norm: Whether to apply layer normalization.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    action_dim: int
    action_sequence: int
    layer_norm: bool = False
    encoder: nn.Module = None
    use_gru: bool = False

    def setup(self) -> None:
        if not self.use_gru:
            self.actor_net = MLP(
                (*self.hidden_dims, self.action_dim),
                activate_final=False,
                layer_norm=self.layer_norm,
            )
        else:
            self.actor_net = MLP(
                self.hidden_dims,
                activate_final=False,
                layer_norm=self.layer_norm,
            )
            self.gru = nn.RNN(nn.GRUCell(self.hidden_dims[-1]))
            self.actor_head = nn.Dense(self.action_dim, kernel_init=default_init())

    @nn.compact
    def __call__(self, observations, goals=None, actions=None, times=None, is_encoded=False):
        """Return the vectors at the given states, actions, and times.

        Args:
            observations: Observations (batch_size, obs_dim) or (obs_dim).
            actions: Actions (batch_size, action_sequence, action_dim) or (action_sequence, action_dim).
            times: Times (optional) (batch_size, 1).
            is_encoded: Whether the observations are already encoded.
        """
        # Handle non-batched inputs
        batched = actions.ndim == 3
        if not batched:
            observations = observations[None]
            actions = actions[None]
            if goals is not None:
                goals = goals[None]

        # Encode observations if needed
        if not is_encoded and self.encoder is not None:
            observations = self.encoder(observations)
            if goals is not None:
                goals = self.encoder(goals)

        # Repeat observations to match action sequence length
        B = observations.shape[0]
        H = self.action_sequence
        repeated_obs = jnp.repeat(observations[:, None], H, axis=1)  # (B, H, OD)
        if goals is not None:
            repeated_goals = jnp.repeat(goals[:, None], H, axis=1)  # (B, H, GD)

        action_sequence_id = jnp.tile(jnp.eye(H)[None, :, :], (B, 1, 1))  # (B, H, H)

        # Prepare inputs for GRU
        if times is not None:
            times = jnp.tile(times[:, None], (1, H, 1))
            if goals is not None:
                inputs = jnp.concatenate([repeated_obs, actions, action_sequence_id, repeated_goals, times], axis=-1)
            else:
                inputs = jnp.concatenate([repeated_obs, actions, action_sequence_id, times], axis=-1)
        else:
            if goals is not None:
                inputs = jnp.concatenate([repeated_obs, actions, action_sequence_id, repeated_goals], axis=-1)
            else:
                inputs = jnp.concatenate([repeated_obs, actions, action_sequence_id], axis=-1)

        if self.use_gru:
            feat = self.actor_net(inputs)
            v = self.gru(feat)
            v = self.actor_head(v)
        else:
            v = self.actor_net(inputs)
        # Handle non-batched outputs
        if not batched:
            v = v[0]  # (H, action_dim)

        return v


class BROActorVectorField(nn.Module):
    """Actor vector field network for flow matching suitable for action sequence prediction.
    Uses GRU to model temporal relations between observation-action pairs.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        observation_dim: Observation dimension.
        action_dim: Action dimension.
        action_sequence: Number of action steps.
        layer_norm: Whether to apply layer normalization.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    action_dim: int
    depth: int = 2
    encoder: nn.Module = None

    def setup(self) -> None:
        self.mlp = BRONet(
            hidden_dims=self.hidden_dims,
            depth=self.depth,
            output_dim=self.action_dim,
        )

    @nn.compact
    def __call__(self, observations, actions, times=None, is_encoded=False):
        """Return the vectors at the given states, actions, and times.

        Args:
            observations: Observations (batch_size, obs_dim) or (obs_dim).
            actions: Actions (batch_size, action_sequence, action_dim) or (action_sequence, action_dim).
            times: Times (optional) (batch_size, 1).
            is_encoded: Whether the observations are already encoded.
        """
        # Handle non-batched inputs
        if not is_encoded and self.encoder is not None:
            observations = self.encoder(observations)
        if times is None:
            inputs = jnp.concatenate([observations, actions], axis=-1)
        else:
            inputs = jnp.concatenate([observations, actions, times], axis=-1)

        v = self.mlp(inputs)

        return v


class ActorVectorFieldV3(nn.Module):
    """Actor vector field network for flow matching suitable for action sequence prediction.
    Uses GRU to model temporal relations between observation-action pairs.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        observation_dim: Observation dimension.
        action_dim: Action dimension.
        action_sequence: Number of action steps.
        layer_norm: Whether to apply layer normalization.
        encoder: Optional encoder module to encode the inputs.
    """

    hidden_dims: Sequence[int]
    action_dim: int
    action_sequence: int
    layer_norm: bool = False
    encoder: nn.Module = None
    use_gru: bool = False

    def setup(self) -> None:
        if not self.use_gru:
            self.actor_net = MLP(
                (*self.hidden_dims, self.action_dim),
                activate_final=False,
                layer_norm=self.layer_norm,
            )
        else:
            self.actor_net = MLP(
                self.hidden_dims,
                activate_final=False,
                layer_norm=self.layer_norm,
            )
            self.gru = nn.RNN(nn.GRUCell(self.hidden_dims[-1]))
            self.actor_head = nn.Dense(self.action_dim, kernel_init=default_init())

    @nn.compact
    def __call__(self, observations, actions=None, rs=None, times=None, is_encoded=False):
        """Return the vectors at the given states, actions, and times.

        Args:
            observations: Observations (batch_size, obs_dim) or (obs_dim).
            actions: Actions (batch_size, action_sequence, action_dim) or (action_sequence, action_dim).
            rs: Times (optional) (batch_size, 1).
            times: Times (optional) (batch_size, 1).
            is_encoded: Whether the observations are already encoded.
        """
        # Handle non-batched inputs
        batched = observations.ndim == 2
        if not batched:
            observations = observations[None]
            actions = actions[None]

        # Encode observations if needed
        if not is_encoded and self.encoder is not None:
            observations = self.encoder(observations)

        # Repeat observations to match action sequence length
        B = observations.shape[0]
        H = self.action_sequence
        repeated_obs = jnp.repeat(observations[:, None], H, axis=1)  # (B, H, OD)

        action_sequence_id = jnp.tile(jnp.eye(H)[None, :, :], (B, 1, 1))  # (B, H, H)

        # Prepare inputs for GRU
        if times is not None:
            assert rs is not None, 'rs must be provided if times is provided'
            times = jnp.tile(times[:, None], (1, H, 1))
            rs = jnp.tile(rs[:, None], (1, H, 1))
            inputs = jnp.concatenate([repeated_obs, actions, action_sequence_id, rs, times], axis=-1)
        else:
            inputs = jnp.concatenate([repeated_obs, actions, action_sequence_id], axis=-1)

        if self.use_gru:
            feat = self.actor_net(inputs)
            v = self.gru(feat)
            v = self.actor_head(v)
        else:
            v = self.actor_net(inputs)
        # Handle non-batched outputs
        if not batched:
            v = v[0]  # (H, action_dim)

        return v


