"""Traitement du signal de VoxVeil.

Ce paquet ne dépend que de numpy, scipy et soundfile : aucun modèle
d'apprentissage, aucun code web. Il est testé seul (voir tests/).
"""

from .io import AudioError, load_audio, resample, save_audio, to_mono
from .framing import frame_signal, overlap_add, sqrt_hann
from .lpc import autocorrelation, levinson_durbin, lpc, lpc_envelope, estimate_formants
from .mcadams import McAdamsResult, anonymize_mcadams, mcadams_poles
from .vad import VadResult, energy_zcr_vad
from .metrics import rms_db, snr_db

__all__ = [
    "AudioError", "load_audio", "resample", "save_audio", "to_mono",
    "frame_signal", "overlap_add", "sqrt_hann",
    "autocorrelation", "levinson_durbin", "lpc", "lpc_envelope", "estimate_formants",
    "McAdamsResult", "anonymize_mcadams", "mcadams_poles",
    "VadResult", "energy_zcr_vad",
    "rms_db", "snr_db",
]
