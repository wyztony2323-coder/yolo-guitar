import librosa
import numpy as np

def estimate_pitch(segment, sr, fmin=librosa.note_to_hz('C3'), fmax=librosa.note_to_hz('C6')):
    # Compute autocorrelation of input segment.
    r = librosa.autocorrelate(segment)
    
    # Define lower and upper limits for the autocorrelation argmax.
    i_min = sr/fmax
    i_max = sr/fmin
    r[:int(i_min)] = 0
    r[int(i_max):] = 0
    
    # Find the location of the maximum autocorrelation.
    i = r.argmax()
    f0 = float(sr)/i
    return f0

def generate_sine(f0, sr, n_duration):
    n = np.arange(n_duration)
    return 0.2*np.sin(2*np.pi*f0*n/float(sr))

def estimate_pitch_and_generate_sine(x, onset_samples, i, sr):
    n0 = int(onset_samples[i]*sr)
    n1 = int(onset_samples[i+1]*sr)
    f0 = estimate_pitch(x[n0:n1], sr)
    return generate_sine(f0, sr, n1-n0)

def harmonic_summation(log_cqt, bins_per_octave, harmonic_degree):
    log_cqt_harmonic_sum = np.copy(log_cqt)

    R = 1200 / bins_per_octave
    harmonic_series_idxes = (1200 / R * np.log2(np.arange(harmonic_degree)+1)).astype(int)

    start_idx = 0    
    while len(harmonic_series_idxes) > 1:
        for i in range(start_idx, log_cqt_harmonic_sum.shape[0] - harmonic_series_idxes[-1]):
            log_cqt_harmonic_sum[i, :] = np.sum(log_cqt_harmonic_sum[i + harmonic_series_idxes, :], axis=0)
        start_idx = start_idx + log_cqt_harmonic_sum.shape[0] - harmonic_series_idxes[-1]
        harmonic_series_idxes = np.delete(harmonic_series_idxes, -1)

    return log_cqt_harmonic_sum

def extract_melody(log_cqt, threshold=0):
    melody_spectrogram = np.ones_like(log_cqt) * np.min(log_cqt)
    max_idxes = np.argmax(log_cqt, axis=0)
    _idxes = log_cqt[max_idxes, np.arange(len(max_idxes))] > threshold
    max_idxes = max_idxes[_idxes]
    valid_idxes = np.arange(log_cqt.shape[1])[_idxes]
    melody_spectrogram[max_idxes, valid_idxes] = log_cqt[max_idxes, valid_idxes]
    return melody_spectrogram, valid_idxes

def spectrogram_idx_to_frequency(idx):
    return 2**((24+idx-69)/12)*440

def calculate_spectrogram(x, sr, cfg, display=False, axis=None):
    spectrogram = cfg['Spectrogram']
    cqt = librosa.cqt(x, sr=sr, hop_length=spectrogram.getint('hop_length'), 
                      fmin=librosa.note_to_hz(spectrogram['note_min']),
                      n_bins=spectrogram.getint('n_bins'), 
                      bins_per_octave=spectrogram.getint('bins_per_octave'))
    cqt_mag = librosa.magphase(cqt)[0]**2
    log_cqt = librosa.core.amplitude_to_db(cqt_mag ,ref=np.max) 

    # log_cqt = cqt_thresholded(log_cqt, spectrogram.getint('cqt_threshold'))

    if display:
        librosa.display.specshow(log_cqt, sr=sr, x_axis='time', y_axis='cqt_note', 
                                hop_length=spectrogram.getfloat('hop_length'),
                                fmin=librosa.note_to_hz(spectrogram['note_min']),
                                bins_per_octave=spectrogram.getint('bins_per_octave'), ax=axis)

    return log_cqt

def cqt_thresholded(cqt,thres):
    new_cqt=np.copy(cqt)
    new_cqt[new_cqt<thres]=-120
    return new_cqt

def calc_onset_env(cqt, sr, hop_length):
    return librosa.onset.onset_strength(S=cqt, sr=sr, aggregate=np.mean, hop_length=hop_length)

def calc_onset(cqt, sr, hop_length, pre_post_max, backtrack=True):
    onset_env=calc_onset_env(cqt, sr, hop_length)
    onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env,
                                           sr=sr, units='frames', 
                                           hop_length=hop_length, 
                                           backtrack=backtrack,
                                           pre_max=pre_post_max,
                                           post_max=pre_post_max)
    onset_boundaries = np.concatenate([[0], onset_frames, [cqt.shape[1]]])
    onset_times = librosa.frames_to_time(onset_boundaries, sr=sr, hop_length=hop_length)
    return [onset_times, onset_boundaries, onset_env]

def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Transcribe audio to MIDI with Basic Pitch.")
    parser.add_argument("audio", type=Path, help="Input audio file")
    parser.add_argument("--weights", type=Path, required=True, help="Basic Pitch PyTorch checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Output MIDI file")
    args = parser.parse_args()

    for path in (args.audio, args.weights):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    from basic_pitch_torch.inference import predict

    _, midi, _ = predict(str(args.audio), model_path=str(args.weights))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(args.output))


if __name__ == "__main__":
    main()
