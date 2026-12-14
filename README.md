# Biosignal analysis

MATLAB code, data and report for the 1st BioSignals assignment (Neuroinformatics).
Author: Dimitris Papakonstantinou.

The assignment covers:

| Task | Topic |
|------|-------|
| A1 | Spectral analysis of an EEG, an ECG and a heart-rate series (FFT, periodogram, Welch PSD) |
| A2 | Signal Analyzer app and spectro-temporal analysis (spectrogram, wavelet scalogram) |
| A3 | Role of the filter order (FIR high-pass on ECG, 60 Hz band-stop, Butterworth / SOS) |
| A4 | Independent component analysis of a fetal ECG recording (JADE, FastICA), non-determinism of ICA |
| B1 | Epilepsy data: least informative sensor (Hjorth descriptors, t-test ranking, LDA) |
| B2 | Epilepsy data: PSD band-power features instead of Hjorth descriptors |

Part B uses a train/test split by seizure (train: seizures 1–6, test: seizures 7–8) and
4-fold cross-validation by seizure, instead of testing on the training data.

The full write-up with all figures and tables is in
[`report/BioSignals_Assignment_Report.pdf`](report/BioSignals_Assignment_Report.pdf).

## Files

| File | Content |
|------|---------|
| `biosignals_assignment.m` | The whole analysis (A1–A4, B1, B2) in one script, with local functions at the end |
| `jadeR.m` | JADE ICA by J.-F. Cardoso (course material, public domain) |
| `eeg_data.mat` | EEG, variable `eeg`, 801 samples, 50 Hz |
| `ECG_9.mat` | ECG, variable `x`, 2250 samples, 250 Hz |
| `ECG_60Hz_data.mat` | ECG with 60 Hz power-line noise, variable `x`, 1000 samples, 250 Hz |
| `HR_unknown.mat` | Heart-rate series, variable `hr_unknown`, 880 values at 1 Hz |
| `FOETAL_ECG.dat` | Fetal ECG recording: time column + 8 sensors, 250 Hz, 2500 samples |
| `sz1_ict.dat` … `sz8_pre.dat` | Epilepsy ECoG: 8 seizures, ictal and pre-ictal, 76 sensors × 4000 samples, 400 Hz |
| `README.EPILEPSY` | Description of the epilepsy data set |
| `report/` | The report (PDF) |

## How to run

1. Put all the files in the same folder and make it MATLAB's current folder.
2. Keep the script's name exactly `biosignals_assignment.m`.
3. Run the whole file at once (**Run** / F5). The script uses local functions, which
   do not work with *Run Section*.

If MATLAB seems stuck at the start, run `clear all` and try again.

### Requirements

- MATLAB (tested in MATLAB Online)
- Signal Processing Toolbox
- Statistics and Machine Learning Toolbox (`classify`, `tinv`)
- Bioinformatics Toolbox (`rankfeatures`)
- Wavelet Toolbox (optional, for the `cwt` scalograms in A2)

The FastICA toolbox is optional: if it is not on the path, a short FastICA written in
the script is used.

## Data sources

- EEG, ECG, heart-rate and fetal ECG files: course material (SignalProcessingBasics_2019).
- Epilepsy data: Kramer, M.A., Kolaczyk, E.D., and Kirsch, H.E. (2008).
  Emergent network topology at seizure onset in humans. *Epilepsy Research*, 79, 173–186.
