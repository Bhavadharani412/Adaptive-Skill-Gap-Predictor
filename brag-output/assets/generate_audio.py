"""
Synthesizes a studio-quality 28-second 48kHz stereo launch soundtrack with
synchronized transition SFX (whooshes, chimes, sub-impacts) for the ASGP
Hyperframes launch video.
"""
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter

SR = 48000
DURATION = 28.0
N = int(SR * DURATION)
T = np.arange(N, dtype=np.float64) / SR


def lowpass(sig: np.ndarray, cutoff: float, order: int = 3) -> np.ndarray:
    b, a = butter(order, min(cutoff / (SR * 0.5), 0.99), btype="low")
    return lfilter(b, a, sig)


def bandpass(sig: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    b, a = butter(order, [max(lo / (SR * 0.5), 1e-4), min(hi / (SR * 0.5), 0.99)], btype="band")
    return lfilter(b, a, sig)


def add_pad(L: np.ndarray, R: np.ndarray, start: float, dur: float, freqs: list[float], vol: float = 0.14) -> None:
    i0 = int(start * SR)
    n = min(int(dur * SR), N - i0)
    if n <= 0:
        return
    t = np.arange(n) / SR
    env = np.ones(n)
    atk = min(int(0.8 * SR), n // 3)
    rel = min(int(1.2 * SR), n // 3)
    env[:atk] = np.sin(0.5 * np.pi * np.linspace(0, 1, atk)) ** 2
    env[-rel:] = np.cos(0.5 * np.pi * np.linspace(0, 1, rel)) ** 2

    sig_l = np.zeros(n)
    sig_r = np.zeros(n)
    for idx, f in enumerate(freqs):
        # Warm stereo detuned oscillators with subtle 2nd harmonic
        detune = 1.0025 if idx % 2 == 0 else 0.9975
        w1 = np.sin(2 * np.pi * f * t) + 0.22 * np.sin(2 * np.pi * 2 * f * t + 0.4)
        w2 = np.sin(2 * np.pi * f * detune * t + 0.7) + 0.18 * np.sin(2 * np.pi * 2 * f * detune * t)
        sig_l += w1 * 0.65 + w2 * 0.35
        sig_r += w2 * 0.65 + w1 * 0.35

    sig_l = lowpass(sig_l / max(1, len(freqs)), 1800.0) * env * vol
    sig_r = lowpass(sig_r / max(1, len(freqs)), 1800.0) * env * vol
    L[i0:i0 + n] += sig_l
    R[i0:i0 + n] += sig_r


def add_bass(L: np.ndarray, R: np.ndarray, start: float, dur: float, freq: float, vol: float = 0.20) -> None:
    i0 = int(start * SR)
    n = min(int(dur * SR), N - i0)
    if n <= 0:
        return
    t = np.arange(n) / SR
    env = np.ones(n)
    atk = min(int(0.05 * SR), n // 4)
    rel = min(int(0.35 * SR), n // 3)
    env[:atk] = np.linspace(0, 1, atk)
    env[-rel:] = np.linspace(1, 0, rel)
    wave = np.sin(2 * np.pi * freq * t) + 0.30 * np.sin(2 * np.pi * 2 * freq * t)
    wave = lowpass(wave, 260.0) * env * vol
    L[i0:i0 + n] += wave
    R[i0:i0 + n] += wave


def add_pluck(L: np.ndarray, R: np.ndarray, start: float, freq: float, vol: float = 0.12, pan: float = 0.0) -> None:
    i0 = int(start * SR)
    dur = 0.42
    n = min(int(dur * SR), N - i0)
    if n <= 0:
        return
    t = np.arange(n) / SR
    env = np.exp(-t * 9.5) * np.minimum(1.0, t / 0.005)
    wave = (
        np.sin(2 * np.pi * freq * t)
        + 0.40 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-t * 14.0)
        + 0.15 * np.sin(2 * np.pi * 3 * freq * t) * np.exp(-t * 22.0)
    )
    wave = lowpass(wave, 3600.0) * env * vol
    gain_l = np.sqrt(0.5 * (1.0 - pan))
    gain_r = np.sqrt(0.5 * (1.0 + pan))
    L[i0:i0 + n] += wave * gain_l
    R[i0:i0 + n] += wave * gain_r


def add_kick(L: np.ndarray, R: np.ndarray, start: float, vol: float = 0.24) -> None:
    i0 = int(start * SR)
    n = min(int(0.24 * SR), N - i0)
    if n <= 0:
        return
    t = np.arange(n) / SR
    f_inst = 46.0 + 115.0 * np.exp(-t * 36.0)
    phase = 2 * np.pi * np.cumsum(f_inst) / SR
    env = np.exp(-t * 14.0) * np.minimum(1.0, t / 0.003)
    wave = np.sin(phase) * env * vol
    L[i0:i0 + n] += wave
    R[i0:i0 + n] += wave


def add_hat(L: np.ndarray, R: np.ndarray, start: float, vol: float = 0.035, pan: float = 0.15) -> None:
    rng = np.random.default_rng(int(start * 1000) + 17)
    i0 = int(start * SR)
    n = min(int(0.06 * SR), N - i0)
    if n <= 0:
        return
    t = np.arange(n) / SR
    noise = rng.normal(0, 1, n)
    sig = bandpass(noise, 6500.0, 12500.0) * np.exp(-t * 65.0) * vol
    L[i0:i0 + n] += sig * (1.0 - max(0.0, pan))
    R[i0:i0 + n] += sig * (1.0 + min(0.0, pan))


def add_whoosh(L: np.ndarray, R: np.ndarray, center: float, dur: float = 0.55, vol: float = 0.16) -> None:
    rng = np.random.default_rng(int(center * 1000) + 99)
    i0 = max(0, int((center - dur * 0.55) * SR))
    n = min(int(dur * SR), N - i0)
    if n <= 0:
        return
    t = np.arange(n) / SR
    env = np.sin(np.pi * (t / dur)) ** 2
    noise = rng.normal(0, 1, n)
    swept = bandpass(noise, 350.0, 2800.0) * env * vol
    pan_sweep = np.linspace(-0.4, 0.4, n)
    L[i0:i0 + n] += swept * (0.75 - 0.35 * pan_sweep)
    R[i0:i0 + n] += swept * (0.75 + 0.35 * pan_sweep)


def add_chime(L: np.ndarray, R: np.ndarray, start: float, base_freq: float = 1046.5, vol: float = 0.11) -> None:
    for idx, mult in enumerate([1.0, 1.5, 2.0]):
        add_pluck(L, R, start + idx * 0.055, base_freq * mult, vol=vol * (0.85 ** idx), pan=(-0.3 + 0.3 * idx))


def add_sub_impact(L: np.ndarray, R: np.ndarray, start: float, vol: float = 0.28) -> None:
    i0 = int(start * SR)
    n = min(int(0.85 * SR), N - i0)
    if n <= 0:
        return
    t = np.arange(n) / SR
    f_inst = 38.0 + 70.0 * np.exp(-t * 14.0)
    phase = 2 * np.pi * np.cumsum(f_inst) / SR
    env = np.exp(-t * 4.5) * np.minimum(1.0, t / 0.008)
    wave = np.sin(phase) * env * vol
    L[i0:i0 + n] += wave
    R[i0:i0 + n] += wave


def main() -> None:
    L = np.zeros(N, dtype=np.float64)
    R = np.zeros(N, dtype=np.float64)

    # Chord progression in C major / A minor (Apple keynote warm harmonic palette)
    # Act 1 (0-4s): Am9 | Act 2 (4-8s): Fmaj9 | Act 3 (8-14s): Cmaj9 -> G6 | Act 4 (14-22s): Am9 -> Fmaj9 -> Cmaj9 -> G6 | Act 5 (22-28s): Cmaj9 resolve
    chords = [
        (0.0, 4.2, [220.0, 261.63, 329.63, 392.0, 493.88], 55.0, 0.14),    # Am9
        (4.0, 4.2, [174.61, 220.0, 261.63, 329.63, 392.0], 43.65, 0.14),   # Fmaj9
        (8.0, 3.2, [261.63, 329.63, 392.0, 493.88, 587.33], 65.41, 0.16),  # Cmaj9
        (11.0, 3.2, [196.0, 246.94, 293.66, 329.63, 440.0], 49.00, 0.16),  # G6
        (14.0, 2.7, [220.0, 261.63, 329.63, 392.0, 493.88], 55.0, 0.17),   # Am9
        (16.6, 2.8, [174.61, 220.0, 261.63, 329.63, 392.0], 43.65, 0.17),  # Fmaj9
        (19.3, 2.8, [261.63, 329.63, 392.0, 493.88, 587.33], 65.41, 0.18), # Cmaj9
        (22.0, 6.0, [261.63, 329.63, 392.0, 493.88, 659.25], 65.41, 0.17), # Cmaj9 bright resolve
    ]
    for st, dur, notes, root, vol in chords:
        add_pad(L, R, st, dur, notes, vol=vol)
        add_bass(L, R, st, min(dur, 2.6 if st < 22.0 else 4.8), root, vol=0.19 if st >= 8.0 else 0.12)

    # 120 BPM pulse & arpeggios
    beat = 0.5  # 120 BPM
    # Act 2 (4.0-8.0s): subtle pulsing plucks
    arp_act2 = [329.63, 392.0, 440.0, 392.0]
    for step in range(16):
        t_hit = 4.0 + step * 0.25
        add_pluck(L, R, t_hit, arp_act2[step % 4], vol=0.065, pan=-0.25 if step % 2 == 0 else 0.25)

    # Act 3 & Act 4 (8.0-22.0s): full clean electronic groove + shimmering arpeggio
    arp_notes = [523.25, 659.25, 783.99, 987.77, 783.99, 659.25, 587.33, 659.25]
    t_cur = 8.0
    step_idx = 0
    while t_cur < 21.85:
        if step_idx % 2 == 0:
            add_kick(L, R, t_cur, vol=0.22 if t_cur >= 14.0 else 0.17)
        else:
            add_hat(L, R, t_cur, vol=0.032, pan=0.22 if (step_idx % 4 == 1) else -0.22)
        add_pluck(
            L, R, t_cur,
            arp_notes[step_idx % len(arp_notes)],
            vol=0.095 if t_cur >= 14.0 else 0.08,
            pan=0.35 * np.sin(step_idx * 0.9),
        )
        t_cur += 0.25
        step_idx += 1

    # Synchronized transition SFX matching storyboard cuts
    add_chime(L, R, 0.30, base_freq=783.99, vol=0.10)   # Opening shimmer
    add_sub_impact(L, R, 1.00, vol=0.18)                # Title lock-in
    add_whoosh(L, R, 4.00, dur=0.55, vol=0.15)          # Act 1 -> Act 2
    add_whoosh(L, R, 7.85, dur=0.60, vol=0.18)          # Riser into Act 3
    add_sub_impact(L, R, 8.00, vol=0.28)                # Act 3 Solution reveal
    add_chime(L, R, 8.05, base_freq=1046.5, vol=0.11)   # Solution chime
    add_pluck(L, R, 8.60, 1046.5, vol=0.09, pan=-0.3)   # Pillar 1 tick
    add_pluck(L, R, 9.45, 1174.66, vol=0.09, pan=0.0)   # Pillar 2 tick
    add_pluck(L, R, 10.30, 1318.51, vol=0.09, pan=0.3)  # Pillar 3 tick
    add_whoosh(L, R, 14.00, dur=0.50, vol=0.17)         # Product Showcase 1
    add_whoosh(L, R, 16.60, dur=0.45, vol=0.14)         # Product Showcase 2
    add_whoosh(L, R, 19.30, dur=0.45, vol=0.14)         # Product Showcase 3
    add_sub_impact(L, R, 22.00, vol=0.25)               # Act 5 Closing impact
    add_chime(L, R, 22.15, base_freq=1046.5, vol=0.13)  # Closing chord chime

    # Master fade-in (0.25s) and smooth fade-out (2.2s)
    fade_in = int(0.25 * SR)
    fade_out = int(2.2 * SR)
    L[:fade_in] *= np.linspace(0, 1, fade_in)
    R[:fade_in] *= np.linspace(0, 1, fade_in)
    L[-fade_out:] *= np.cos(0.5 * np.pi * np.linspace(0, 1, fade_out)) ** 2
    R[-fade_out:] *= np.cos(0.5 * np.pi * np.linspace(0, 1, fade_out)) ** 2

    # Soft mastering limiter & normalize to -1.5 dBFS
    stereo = np.stack([L, R], axis=1)
    stereo = np.tanh(stereo * 1.15)
    peak = float(np.max(np.abs(stereo))) + 1e-9
    stereo = stereo * (0.84 / peak)

    pcm16 = (stereo * 32767.0).astype(np.int16)
    out_paths = [
        Path(__file__).resolve().parent / "soundtrack.wav",
        Path(__file__).resolve().parent.parent / "hyperframes" / "assets" / "soundtrack.wav",
    ]
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(str(p), SR, pcm16)
        print(f"Wrote {p} ({DURATION}s, {SR}Hz stereo)")


if __name__ == "__main__":
    main()
