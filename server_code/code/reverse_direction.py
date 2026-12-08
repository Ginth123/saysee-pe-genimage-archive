"""Physical stages are x0=original to x4=most blurred; prediction goes 4 to 0."""
import numpy as np

PHYSICAL_ORDER = (4, 3, 2, 1, 0)
PUBLIC_NAMES = {
    'causal_ridge': 'reverse_ridge',
    'causal_mlp': 'reverse_mlp',
    'initial_only_ridge': 'most_blurred_only_ridge',
    'causal_upper_only': 'reverse_upper_only',
    'causal_first_stage': 'reverse_first_stage',
    'single_smoothing': 'reverse_first_step_magnitude',
    'previous_change': 'reverse_previous_change',
    'static_oneclass': 'most_blurred_static_oneclass',
}


def reverse_sequence(z):
    if z.ndim != 3 or z.shape[1] != 5 or not np.issubdtype(z.dtype, np.floating):
        raise ValueError('Expected floating physical trajectory [N,5,D]')
    if not np.isfinite(z).all():
        raise ValueError('Non-finite trajectory')
    return np.ascontiguousarray(z[:, ::-1, :])
