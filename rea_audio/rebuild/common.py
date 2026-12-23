"""What several layers need."""
import numpy as np

SR = 44100


def db(power):
    return 10 * np.log10(np.maximum(power, 1e-12))


def between(at, points, rows):
    """Rows of numbers given at some points, read at others: straight lines in between, held beyond the ends."""
    i = np.clip(np.searchsorted(points, at, "right") - 1, 0, max(len(points) - 2, 0))
    j = np.minimum(i + 1, len(points) - 1)
    u = np.clip((at - points[i]) / np.maximum(points[j] - points[i], 1e-9), 0, 1).astype(np.result_type(rows.real, np.float32))[:, None]
    return rows[i] * (1 - u) + rows[j] * u


def overlap(parts, hop):
    """Windows (..., window, sample) laid hop samples apart and added up."""
    *channels, count, size = parts.shape
    out, every = np.zeros((*channels, count * hop + 2 * size), np.float32), size // hop
    for i in range(every):
        part = parts[..., i::every, :].reshape(*channels, -1)
        out[..., i * hop:i * hop + part.shape[-1]] += part
    return out
