"""Check the STFT foundation in two steps (prints numbers, no figure).

1. COLA: Hann windows at hop 1024 sum to exactly 1; at hop 1536 they ripple.
2. Round trip: istft(stft(voice)) matches the input to < 1e-10.
Writes audio_out/snd01_roundtrip.wav.
"""

from common import input_path, save_sound
import numpy as np

from audio_io import load_audio
from stft import hann, stft, istft

N, HOP, BAD_HOP = 2048, 1024, 1536


def main():
    x = load_audio(input_path("voice"))
    check_cola()             # 1. printed window sums
    check_round_trip(x)      # 2. snd01


def window_sum(hop, n_windows=12):
    """Add shifted copies of the window, as overlap-add does."""
    w = hann(N)
    total = np.zeros((n_windows - 1) * hop + N)
    for m in range(n_windows):
        total[m * hop : m * hop + N] += w
    return total


def check_cola():
    """Do overlapping Hann windows add up to a flat 1? Yes at hop 1024, no at 1536."""
    for hop in [HOP, BAD_HOP]:
        middle = window_sum(hop)[N : -N]  # ignore the ramps at the two ends
        print(f"hop {hop}: window sum between {middle.min():.4f} and {middle.max():.4f}")
    assert np.allclose(window_sum(HOP)[N : -N], 1)


def check_round_trip(x):
    """stft then istft should give back exactly the input."""
    S = stft(x, N, HOP)
    y = istft(S, N, HOP, length=len(x))
    error = np.max(np.abs(y - x))
    print(f"round trip: S shape {S.shape}, max error {error:.2e}")
    assert error < 1e-10
    save_sound("snd01_roundtrip", y)


if __name__ == "__main__":
    main()
