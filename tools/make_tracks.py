"""Generate original royalty-free instrumental background tracks for SamdixDev reels."""
import sys, os
import numpy as np
from scipy.signal import butter, sosfilt
from scipy.io import wavfile

SR = 44100
rng = np.random.default_rng(7)

def lp(x, fc, order=2):
    return sosfilt(butter(order, fc, 'low', fs=SR, output='sos'), x)

def hp(x, fc, order=2):
    return sosfilt(butter(order, fc, 'high', fs=SR, output='sos'), x)

def midi(n):
    return 440.0 * 2 ** ((n - 69) / 12)

def env(n, a, d, s, r, hold):
    a, d, r, hold = int(a*SR), int(d*SR), int(r*SR), int(hold*SR)
    e = np.zeros(n)
    i = 0
    seg = np.linspace(0, 1, max(a, 1), endpoint=False); e[i:i+len(seg)] = seg[:n-i]; i += len(seg)
    if i < n:
        seg = np.linspace(1, s, max(d, 1), endpoint=False); e[i:i+len(seg)] = seg[:n-i]; i += len(seg)
    if i < n:
        k = max(hold - i, 0); e[i:i+k] = s; i += k
    if i < n:
        seg = np.linspace(s, 0, max(r, 1)); e[i:i+len(seg)] = seg[:n-i]
    return e

def saw(f, n, detune=0.0):
    t = np.arange(n) / SR
    out = 0
    for dt in (-detune, 0, detune):
        ph = (t * f * (1 + dt) + rng.random()) % 1.0
        out = out + (2 * ph - 1)
    return out / 3

def kick(n=int(0.35*SR)):
    t = np.arange(n) / SR
    f = 45 + 110 * np.exp(-t * 30)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t * 9) * 1.0

def snare(n=int(0.25*SR)):
    t = np.arange(n) / SR
    noise = hp(rng.standard_normal(n), 1500) * np.exp(-t * 18)
    tone = np.sin(2*np.pi*190*t) * np.exp(-t * 25)
    return 0.45 * noise + 0.35 * tone

def hat(n=int(0.06*SR), open_=False):
    if open_:
        n = int(0.22*SR)
    t = np.arange(n) / SR
    return hp(rng.standard_normal(n), 7000) * np.exp(-t * (18 if open_ else 70)) * 0.22

def clap(n=int(0.2*SR)):
    t = np.arange(n) / SR
    x = hp(rng.standard_normal(n), 1200)
    e = np.exp(-t*20) + 0.6*np.exp(-np.maximum(t-0.012, 0)*60)*(t > 0.012)
    return lp(x, 6000) * e * 0.4

def place(buf, sig, start, gain=1.0):
    s = int(start)
    if s >= len(buf):
        return
    e = min(len(buf), s + len(sig))
    buf[s:e] += sig[:e-s] * gain

def reverb(x, mix=0.25):
    out = x.copy()
    for d, g in ((0.0297, 0.5), (0.0371, 0.45), (0.0411, 0.42), (0.0437, 0.4), (0.113, 0.25), (0.167, 0.18)):
        k = int(d * SR)
        y = np.zeros_like(x)
        y[k:] = x[:-k] * g
        for _ in range(3):
            y2 = np.zeros_like(y); y2[k:] = y[:-k] * g; y = y + y2
        out = out + lp(y, 4500) * mix / 3
    return out

STYLES = {
    # name: bpm, root midi, chord progression (semitone offsets of chord roots + quality), feel
    "tech-pulse":   dict(bpm=118, root=57, prog=[(0,'m'),(8,'M'),(3,'M'),(10,'M')], swing=0.0, arp=True,  hats='16', four=True),
    "lofi-studio":  dict(bpm=84,  root=60, prog=[(0,'M7'),(9,'m7'),(5,'M7'),(7,'7')], swing=0.12, arp=False, hats='8', four=False),
    "bright-build": dict(bpm=110, root=62, prog=[(0,'M'),(7,'M'),(9,'m'),(5,'M')], swing=0.0, arp=True,  hats='8', four=True),
    "night-drive":  dict(bpm=100, root=55, prog=[(0,'m'),(5,'m'),(10,'M'),(3,'M')], swing=0.05, arp=True, hats='16', four=False),
    "clean-launch": dict(bpm=122, root=64, prog=[(0,'M'),(5,'M'),(9,'m'),(7,'M')], swing=0.0, arp=False, hats='16', four=True),
    "soft-focus":   dict(bpm=90,  root=58, prog=[(0,'m7'),(5,'m7'),(10,'M7'),(8,'M7')], swing=0.1, arp=True, hats='8', four=False),
}

QUAL = {'M':[0,4,7,12], 'm':[0,3,7,12], 'M7':[0,4,7,11], 'm7':[0,3,7,10], '7':[0,4,7,10]}

def make(name, seconds=60):
    p = STYLES[name]
    beat = 60.0 / p['bpm']
    bar = beat * 4
    n = int(seconds * SR)
    drums = np.zeros(n); bass = np.zeros(n); pad = np.zeros(n); lead = np.zeros(n)
    nbars = int(np.ceil(seconds / bar))
    for b in range(nbars):
        t0 = b * bar * SR
        ci = b % len(p['prog'])
        off, q = p['prog'][ci]
        croot = p['root'] + off
        intro = b < 2
        # pad chord
        dur = bar
        L = int(dur * SR) + int(0.6*SR)
        chord = 0
        for iv in QUAL[q]:
            chord = chord + saw(midi(croot + iv), L, 0.004)
        chord = lp(chord, 1400 if not intro else 900) * env(L, 0.25, 0.3, 0.7, 0.6, int(dur*SR)/SR) * 0.16
        place(pad, chord, t0)
        # bass
        for k in range(4 if p['four'] else 2):
            step = beat if p['four'] else beat * 2
            st = t0 + k * step * SR
            bl = int(step * 0.9 * SR)
            bn = croot - 24 if not (k == 3 and p['four']) else croot - 24 + 7
            sig = lp(saw(midi(bn), bl), 380) * env(bl, 0.005, 0.15, 0.6, 0.05, step*0.8) * 0.5
            if not intro:
                place(bass, sig, st)
        # drums
        for s16 in range(16):
            sw = p['swing'] * beat/4 if s16 % 2 == 1 else 0
            st = t0 + (s16 * beat/4 + sw) * SR
            if intro and b == 0:
                continue
            if p['four']:
                if s16 % 4 == 0: place(drums, kick(), st, 0.9)
            else:
                if s16 in (0, 7, 10): place(drums, kick(), st, 0.9)
            if s16 in (4, 12) and not intro:
                place(drums, snare() if not p['four'] else clap(), st, 0.8)
            if p['hats'] == '16' or s16 % 2 == 0:
                place(drums, hat(open_=(s16 % 4 == 2 and p['four'])), st, 0.9 if s16 % 4 == 2 else 0.6)
        # arp / melody
        if p['arp'] and not intro:
            notes = [croot + 12 + iv for iv in QUAL[q][:3]] + [croot + 24]
            for k in range(8):
                st = t0 + k * beat/2 * SR
                nn = notes[(k * 3 + b) % len(notes)] if k % 2 == 0 else notes[(k + 1) % len(notes)]
                ln = int(beat/2 * SR * 1.6)
                sig = lp(saw(midi(nn), ln, 0.002), 2600) * env(ln, 0.003, 0.12, 0.25, 0.15, beat/4) * 0.12
                place(lead, sig, st)
        elif not intro and b % 2 == 1:
            # gentle keys melody
            for k, iv in enumerate([7, 4, 0, 2] if 'M' in q else [7, 3, 0, 5]):
                st = t0 + k * beat * SR
                ln = int(beat * 1.5 * SR)
                t = np.arange(ln)/SR
                f = midi(croot + 12 + iv)
                sig = (np.sin(2*np.pi*f*t) + 0.3*np.sin(4*np.pi*f*t)) * np.exp(-t*3) * 0.13
                place(lead, sig, st)
    # sidechain-ish pumping on pad when four-on-floor
    if p['four']:
        ph = (np.arange(n) / SR) % beat / beat
        pump = 0.55 + 0.45 * np.minimum(ph / 0.35, 1)
        pad *= pump; bass *= 0.7 + 0.3*pump
    mix = drums * 0.8 + bass + reverb(pad, 0.35) + reverb(lead, 0.3)
    mix = hp(mix, 30)
    if p['bpm'] < 95:  # lofi warmth
        mix = lp(mix, 7000) + rng.standard_normal(n) * 0.004
    mix = np.tanh(mix * 1.4)
    mix /= np.max(np.abs(mix)) + 1e-9
    mix *= 0.89
    fade = int(2.0 * SR)
    mix[-fade:] *= np.linspace(1, 0, fade)
    st = np.stack([mix, np.roll(mix, 9)], axis=1)
    return (st * 32767).astype(np.int16)

if __name__ == '__main__':
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    for name in STYLES:
        wavfile.write(os.path.join(outdir, f'{name}.wav'), SR, make(name))
        print('made', name)
