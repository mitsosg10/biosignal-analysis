%% ========================================================================
%  BioSignals NI Assignment - A1, A2, A3, A4, B1, B2  
%  Run the whole file at once (F5 / Run). Put all data files in the
%  current folder: eeg_data.mat, HR_unknown.mat, ECG_9.mat,
%  FOETAL_ECG.dat and sz1_ict.dat ... sz8_pre.dat.
%  Follows the format of the course scripts (SignalProcessingBasics_2019):
%    script[1] spectral analysis (fft / periodogram / pwelch)  -> A1
%    script[2] HR signals, non-uniform sampling (interp1, fs=1) -> A1
%    signalAnalyzer app, STFT + wavelet                        -> A2
%    script[4] ECG_9 FIR high-pass (fir1, filter/filtfilt)     -> A3
%    script[5] ECG_60Hz_data notch (fir1 / butter)             -> A3
%    script[7] FOETAL_ECG.dat ICA (jadeR / fastica)            -> A4
%
%  Requires Signal Processing Toolbox. jadeR.m and the FastICA toolbox
%  (from the course material) are used if they are on the path; otherwise
%  a built-in FastICA at the end of this file is used.
%  ========================================================================
clear; close all; clc;

%% 0. CONFIGURATION  -------------------------------------------------------
% --- Your three signals for A1/A2 (and the extra part of A3/A4)
cfg(1).file = 'eeg_data.mat';   cfg(1).label = 'EEG';  cfg(1).Fs = 50;   % script[1]
cfg(2).file = 'HR_unknown.mat'; cfg(2).label = 'HR';   cfg(2).Fs = 1;    % already interpolated at 1 Hz (script[2]); 880 s
cfg(3).file = 'ECG_9.mat';      cfg(3).label = 'ECG';  cfg(3).Fs = 250;  % script[4] / slide 31: "load ECG_9, Fs=250"
% (cellVar/cellIdx are only needed for .mat files that store signals in cell arrays)
[cfg.cellVar] = deal('');  [cfg.cellIdx] = deal([]);
fsInterp = 1;   % script[2]: HR (time, value) pairs are interpolated at fs = 1 Hz

% Sampling rate detection, in this order:
%   1) a variable in the file named Fs / fs / srate ...
%   2) a time vector in the file (t_..., time...) -> Fs = 1/median(diff(t));
%      if the time steps are irregular (HR beat-to-beat) -> interpolation
%   3) the cfg value above

% --- Course data for A3 / A4 (sampling rates as given on the slides)
ecg9File    = 'ECG_9.mat';          FsECG9  = 250;   % script[4]
ecg60File   = 'ECG_60Hz_data.mat';  FsECG60 = 250;   % script[5]
foetalFile  = 'FOETAL_ECG.dat';                      % script[7], Fs from time column

%% 0b. LOAD THE THREE SIGNALS  ---------------------------------------------
for k = 1:numel(cfg)
    sig = loadSignal(cfg(k).file, cfg(k).Fs, fsInterp, cfg(k).cellVar, cfg(k).cellIdx);
    D(k).x = sig.x;  D(k).Fs = sig.Fs;  D(k).info = sig.info; %#ok<SAGROW>
    D(k).interpolated = sig.interpolated;
    D(k).label = cfg(k).label;
    if isnan(D(k).Fs)
        error('Sampling rate of %s not found: set cfg(%d).Fs', cfg(k).file, k);
    end
    D(k).N  = size(D(k).x, 1);
    D(k).t  = (0:D(k).N-1)' / D(k).Fs;
    D(k).x1 = D(k).x(:,1);
    % HR given as a heart-rate series (bpm values) rather than raw ECG?
    D(k).isHRseries = strcmp(D(k).label,'HR') && (D(k).interpolated || ...
                      (mean(D(k).x1) > 30 && mean(D(k).x1) < 220 && D(k).Fs <= 10));
    fprintf('%-5s | %s | %d samples x %d ch | Fs = %g Hz | %.1f s%s\n', ...
        D(k).label, D(k).info, D(k).N, size(D(k).x,2), D(k).Fs, D(k).N/D(k).Fs, ...
        repmat(' | HR series (bpm)', 1, D(k).isHRseries));
end

%% ========================================================================
%  A1. SPECTRAL ANALYSIS  
%  ========================================================================
for k = 1:numel(D)
    x = D(k).x1;  Fs = D(k).Fs;  L = numel(x);  tSig = D(k).t;

    if D(k).isHRseries
        % script[2]: detrend is necessary for HR series
        x = detrend(x);
        WINDOW = 256; NOVERLAP = 200; NFFT = 256; fmax = 0.5;
    elseif strcmp(D(k).label,'EEG')
        x = x - mean(x);
        WINDOW = 256; NOVERLAP = 32;  NFFT = 256; fmax = Fs/2;   % script[1]
    else
        % ECG: 8-s windows (2000 samples) -> 0.125 Hz resolution, enough to
        % separate the heart-rate fundamental (~1 Hz) and its harmonics
        x = detrend(x);
        WINDOW = 2^nextpow2(8*Fs); NOVERLAP = WINDOW/2; NFFT = WINDOW; fmax = 40;
    end
    WINDOW = min(WINDOW, L); NOVERLAP = min(NOVERLAP, WINDOW-1); NFFT = max(NFFT, WINDOW);
    fmax = min(fmax, Fs/2);

    % frequency-domain representation via FFT
    Y  = fft(x);
    P2 = abs(Y/L);  P1 = P2(1:floor(L/2)+1);  P1(2:end-1) = 2*P1(2:end-1);
    f  = Fs*(0:floor(L/2))/L;

    % frequency-domain representation via periodogram
    [pxxP, faxisP] = periodogram(x, hamming(L), L, Fs, 'psd');

    % WELCH-technique for estimating PSD
    [pxx, faxis] = pwelch(x, WINDOW, NOVERLAP, NFFT, Fs, 'onesided');
    D(k).pxx = pxx;  D(k).faxis = faxis;

    figure('Name', ['A1 - ' D(k).label], 'Color', 'w');
    subplot(3,2,[1 2]), plot(tSig, D(k).x1), xlabel('time (s)'), axis tight
    title(sprintf('%s  (Fs = %g Hz)', D(k).label, Fs))
    subplot(3,2,3), plot(f, P1), title('Single-Sided Amplitude Spectrum'), xlabel('f (Hz)'), ylabel('|P(f)|'), xlim([0 fmax])
    subplot(3,2,4), plot(faxisP, pxxP), title('periodogram'), xlabel('f (Hz)'), ylabel('PSD'), xlim([0 fmax])
    subplot(3,2,5), plot(faxis, pxx), xlabel('f (Hz)'), ylabel('PSD'), xlim([0 fmax])
    title('Welch-based PSD'), legend(sprintf('%d-samples window, %d overlap', WINDOW, NOVERLAP))
    subplot(3,2,6), plot(faxis, 10*log10(pxx)), xlabel('f (Hz)'), ylabel('PSD (dB/Hz)'), xlim([0 fmax])
    title('Welch-based PSD (dB)')
    if strcmp(D(k).label,'ECG')
        % the baseline drift puts a huge peak at 0 Hz; scale the y-axes to the
        % values above 0.5 Hz so that the heart-rate peaks are visible
        subplot(3,2,3), ylim([0 1.1*max(P1(f>0.5))])
        subplot(3,2,4), ylim([0 1.1*max(pxxP(faxisP>0.5))])
        subplot(3,2,5), ylim([0 1.1*max(pxx(faxis>0.5))])
    end

    % ---- numbers for the report
    if strcmp(D(k).label,'ECG'), f0 = 0.5; else, f0 = 0.02; end   % ignore baseline wander in ECG
    sel = faxis > f0;  fs_ = faxis(sel);  [~, im] = max(pxx(sel));
    fprintf('\n[A1] %s: dominant frequency = %.3f Hz\n', D(k).label, fs_(im));

    if D(k).isHRseries
        fprintf('[A1] HR: mean heart rate = %.1f bpm\n', mean(D(k).x1));
        VLF = bandPow(faxis, pxx, [0.003 0.04]);
        LF  = bandPow(faxis, pxx, [0.04 0.15]);
        HF  = bandPow(faxis, pxx, [0.15 0.40]);
        fprintf('[A1] HRV: VLF = %.3g, LF = %.3g, HF = %.3g, LF/HF = %.2f\n', VLF, LF, HF, LF/HF);
    elseif strcmp(D(k).label,'HR')                 % raw ECG / pulse signal
        r = pkInBand(faxis, pxx, [0.7 min(3.5,Fs/2)]);
        fprintf('[A1] HR: spectral peak %.3f Hz -> %.1f beats/min\n', r, 60*r);
    elseif strcmp(D(k).label,'ECG')
        r = pkInBand(faxis, pxx, [0.7 3.5]);
        fprintf('[A1] ECG: spectral peak in 0.7-3.5 Hz = %.3f Hz -> %.1f beats/min\n', r, 60*r);
        % heart rate from R-peaks (as in script[3]); high-pass first (script[4])
        xr = filtfilt(fir1(32, 8/(Fs/2), 'high'), 1, D(k).x1);
        if abs(min(xr)) > abs(max(xr)), xr = -xr; end          % R-peaks pointing up
        locs = rPeaks(xr, 0.5*max(xr), round(0.3*Fs));   % ~ findpeaks(xr,'MinPeakHeight',..,'MinPeakDistance',..)
        RR = diff(locs)/Fs;
        D(k).tBeat = locs(2:end)/Fs;  D(k).hrBeat = 60./RR;  % beat-to-beat HR (bpm)
        fprintf('[A1] ECG: %d R-peaks, mean RR = %.3f s -> mean HR = %.1f bpm (range %.0f-%.0f)\n', ...
            numel(locs), mean(RR), 60/mean(RR), min(60./RR), max(60./RR));
        figure('Name','A1 - ECG R-peaks','Color','w');
        subplot(2,1,1), plot(D(k).t, xr, D(k).t(locs), xr(locs), 'ro'), axis tight
        xlabel('time (s)'), title('High-passed ECG with detected R-peaks')
        subplot(2,1,2), plot(D(k).tBeat, D(k).hrBeat, '.-'), xlabel('time (s)'), ylabel('HR (bpm)')
        title('Instantaneous heart rate from the ECG')
    end
end

% ---- EEG band powers
bands = {'delta',[0.5 4]; 'theta',[4 8]; 'alpha',[8 13]; 'beta',[13 30]};
FsE = D(1).Fs;  tot = bandPow(D(1).faxis, D(1).pxx, [0.5 FsE/2]);
bp = zeros(size(bands,1),1);
fprintf('\n[A1] EEG relative band power:\n');
for b = 1:size(bands,1)
    r = [bands{b,2}(1) min(bands{b,2}(2), FsE/2)];
    bp(b) = bandPow(D(1).faxis, D(1).pxx, r);
    fprintf('   %-6s %4.1f-%4.1f Hz : %5.1f %%\n', bands{b,1}, r, 100*bp(b)/tot);
end
figure('Name','A1 - EEG bands','Color','w'), bar(100*bp/tot)
set(gca,'XTickLabel',bands(:,1)), ylabel('% of total power'), title('EEG relative band power')

%% ========================================================================
%  A2. SignalAnalyzer APP + SPECTRO-TEMPORAL (STFT and wavelet)
%  ========================================================================
for k = 1:numel(D)
    x = detrend(D(k).x1);  Fs = D(k).Fs;  N = numel(x);
    if D(k).isHRseries, winSec = 64/Fs; else, winSec = 2; end   % HR: 64 samples; EEG/ECG: 2 s
    win  = max(8, min(round(winSec*Fs), floor(N/4)));
    nfft = max(256, 2^nextpow2(win));

    figure('Name', ['A2 - ' D(k).label], 'Color', 'w');
    subplot(2,1,1), plot(D(k).t, D(k).x1), axis tight, xlabel('time (s)'), title([D(k).label ' trace'])
    subplot(2,1,2)
    [s, fS, tS] = spectrogram(x, hamming(win), round(0.9*win), nfft, Fs);
    imagesc(tS, fS, 10*log10(abs(s).^2 + eps)), axis xy, colorbar
    xlabel('time (s)'), ylabel('f (Hz)')
    title(sprintf('STFT spectrogram (window %.1f s, 90%% overlap)', win/Fs))
    if D(k).isHRseries, ylim([0 0.5]); elseif strcmp(D(k).label,'ECG'), ylim([0 40]); end

    if exist('cwt','file') == 2 && N < 2e5                 % Wavelet Toolbox
        figure('Name', ['A2 - ' D(k).label ' wavelet'], 'Color', 'w');
        cwt(x, Fs);  title([D(k).label ' - continuous wavelet transform (scalogram)'])
    end
end

% signals as timetables -> appear in the app with the right sampling rate
eegTT  = timetable(D(1).x1, 'SampleRate', D(1).Fs, 'VariableNames', {'EEG'});
hrTT   = timetable(D(2).x1, 'SampleRate', D(2).Fs, 'VariableNames', {'HR'});
ecgTT  = timetable(D(3).x1, 'SampleRate', D(3).Fs, 'VariableNames', {'ECG'});
openApp = false;                          % true -> open the app now
if openApp, signalAnalyzer(eegTT, hrTT, ecgTT); end

%% ========================================================================
%  A3. ROLE OF THE FILTER ORDER  (based on script[4])
%  ========================================================================

if exist(ecg9File, 'file')
    S = load(ecg9File);  x = getMainVar(S);  Fs = FsECG9;
    if isfield(S,'Fs'), Fs = S.Fs; end
    t = (0:numel(x)-1)'/Fs;
    orders = [4 8 16 32 64 128];
    orders = orders(3*orders < numel(x));
    cols = lines(numel(orders));
    showIdx = t <= min(t(end), 5);                 % first 5 s in the plots

    figure('Name','A3 - ECG_9 FIR order','Color','w');
    subplot(3,1,1), hold on
    subplot(3,1,2), plot(t(showIdx), x(showIdx), 'Color', [.6 .6 .6], 'DisplayName', 'original'), hold on
    subplot(3,1,3), plot(t(showIdx), x(showIdx), 'Color', [.6 .6 .6], 'DisplayName', 'original'), hold on
    fprintf('\n[A3] ECG_9, FIR high-pass 8 Hz:\n');
    for i = 1:numel(orders)
        N = orders(i);
        b = fir1(N, 8/(Fs/2), 'high');
        [H, f] = freqz(b, 1, 2048, Fs);
        filtered_x1 = filter(b, 1, x);           % causal mode
        filtered_x2 = filtfilt(b, 1, x);         % zero-phase mode
        % attenuation at 1 Hz (baseline wander) and gain at 15 Hz (QRS)
        a1  = 20*log10(abs(H(find(f>=1,1))));
        a15 = 20*log10(abs(H(find(f>=15,1))));
        fprintf('   order %3d: delay %5.1f ms | gain @1 Hz %6.1f dB | @15 Hz %5.1f dB\n', ...
            N, 1000*N/2/Fs, a1, a15);
        lbl = sprintf('order %d', N);
        subplot(3,1,1), plot(f, 20*log10(abs(H)+eps), 'Color', cols(i,:), 'LineWidth', 1.2, 'DisplayName', lbl)
        subplot(3,1,2), plot(t(showIdx), filtered_x1(showIdx), 'Color', cols(i,:), 'DisplayName', lbl)
        subplot(3,1,3), plot(t(showIdx), filtered_x2(showIdx), 'Color', cols(i,:), 'DisplayName', lbl)
    end
    subplot(3,1,1), xlim([0 40]), ylim([-80 5]), grid on, legend show
    xlabel('f (Hz)'), ylabel('|H(f)| (dB)'), title('FIR high-pass (cut-off 8 Hz): frequency response vs order')
    subplot(3,1,2), xlabel('time (s)'), title('filter (causal): delay grows with the order'), legend show, axis tight
    subplot(3,1,3), xlabel('time (s)'), title('filtfilt (zero-phase): no delay'), legend show, axis tight

    % ---- report figures: (a) frequency response, (b) causal vs zero-phase for 3 orders
    figure('Name','A3 - FIR frequency response','Color','w'), hold on
    for i = 1:numel(orders)
        b = fir1(orders(i), 8/(Fs/2), 'high');  [H, f] = freqz(b, 1, 4096, Fs);
        plot(f, 20*log10(abs(H)+eps), 'LineWidth', 1.5, 'DisplayName', sprintf('order %d', orders(i)))
    end
    xline(8, 'k--', 'HandleVisibility', 'off'); xlim([0 30]), ylim([-80 5]), grid on
    legend('Location','southeast'), xlabel('f (Hz)'), ylabel('|H(f)| (dB)')
    title('FIR high-pass, cut-off 8 Hz: frequency response for different orders')
    figure('Name','A3 - FIR causal vs zero-phase','Color','w')
    seg = t >= 1 & t <= 3;  selOrd = [8 32 128];
    for j = 1:3
        b = fir1(selOrd(j), 8/(Fs/2), 'high');
        y1 = filter(b, 1, x);  y2 = filtfilt(b, 1, x);
        subplot(3,1,j), plot(t(seg), x(seg)-mean(x), 'Color', [.65 .65 .65]), hold on
        plot(t(seg), y1(seg), 'r'), plot(t(seg), y2(seg), 'b'), grid on, axis tight
        title(sprintf('order %d  (causal delay = %.0f ms)', selOrd(j), 1000*selOrd(j)/2/Fs))
        if j == 1, legend('original','filter (causal)','filtfilt (zero-phase)','Location','northeast'), end
    end
    xlabel('time (s)')
else
    fprintf('\n[A3] %s not found - skipping the script[4] part.\n', ecg9File);
end

% --- script[5]: 60 Hz notch, FIR vs IIR (Butterworth) of different orders
if exist(ecg60File, 'file')
    S = load(ecg60File);  x = getMainVar(S);  Fs = FsECG60;
    if isfield(S,'Fs'), Fs = S.Fs; end
    t = (0:numel(x)-1)'/Fs;  showIdx = t <= min(t(end), 3);
    firOrd = [12 36 100];  iirOrd = [1 3 6];
    figure('Name','A3 - 60 Hz notch','Color','w');
    subplot(2,2,1), hold on, subplot(2,2,2), hold on
    fprintf('\n[A3] ECG_60Hz_data, band-stop 58-62 Hz:\n');
    for N = firOrd(3*firOrd < numel(x))
        b = fir1(N, [58 62]/(Fs/2), 'stop');
        [H, f] = freqz(b, 1, 4096, Fs);
        y = filtfilt(b, 1, x);
        subplot(2,2,1), plot(f, 20*log10(abs(H)+eps), 'DisplayName', sprintf('FIR %d', N))
        subplot(2,2,3), plot(t(showIdx), y(showIdx), 'DisplayName', sprintf('FIR %d', N)), hold on
        fprintf('   FIR order %3d: attenuation @60 Hz = %6.1f dB\n', N, 20*log10(abs(H(find(f>=60,1)))));
    end
    for N = iirOrd
        [b, a] = butter(N, [58 62]/(Fs/2), 'stop');
        [H, f] = freqz(b, a, 4096, Fs);
        y = filtfilt(b, a, x);
        subplot(2,2,2), plot(f, 20*log10(abs(H)+eps), 'DisplayName', sprintf('Butter %d', N))
        subplot(2,2,4), plot(t(showIdx), y(showIdx), 'DisplayName', sprintf('Butter %d', N)), hold on
        fprintf('   IIR order %3d: attenuation @60 Hz = %6.1f dB | stable: %d\n', ...
            N, 20*log10(abs(H(find(f>=60,1)))+eps), all(abs(roots(a)) < 1));
    end
    subplot(2,2,1), xlim([40 80]), ylim([-80 5]), grid on, legend show, title('FIR band-stop'), xlabel('f (Hz)')
    subplot(2,2,2), xlim([40 80]), ylim([-80 5]), grid on, legend show, title('Butterworth band-stop'), xlabel('f (Hz)')
    subplot(2,2,3), legend show, axis tight, xlabel('time (s)'), title('filtered (FIR)')
    subplot(2,2,4), legend show, axis tight, xlabel('time (s)'), title('filtered (IIR)')
else
    fprintf('[A3] %s not found - skipping the script[5] part.\n', ecg60File);
end

% --- Extra: Butterworth band-pass of increasing order on your 3 signals
%     (shows that high order + narrow band in [b,a] form becomes unstable
%      -> second-order sections are the safe implementation)
orders = [1 2 4 6 8];
for k = 1:numel(D)
    x = detrend(D(k).x1);  Fs = D(k).Fs;
    if strcmp(D(k).label,'EEG'),  band = [8 13];           % alpha
    elseif D(k).isHRseries,       band = [0.04 0.15];       % LF band of HRV
    else,                         band = [0.5 40];          % ECG
    end
    Wn = [band(1) min(band(2), 0.45*Fs)]/(Fs/2);
    if strcmp(D(k).label,'EEG'), showSec = 20; else, showSec = 300; end
    showIdx = D(k).t <= showSec;
    cols = lines(numel(orders));
    figure('Name', ['A3 - ' D(k).label ' Butterworth'], 'Color', 'w');
    fprintf('\n[A3] %s Butterworth band-pass %.3g-%.3g Hz:\n', D(k).label, Wn*Fs/2);
    for i = 1:numel(orders)
        n = orders(i);
        [z, p, kk] = butter(n, Wn, 'bandpass');
        sos = zp2sos(z, p, kk);                       % stable form
        [b, a] = butter(n, Wn, 'bandpass');           % transfer-function form
        [H, f] = sosResponse(sos, 4096, Fs);
        y = filtfilt(sos, 1, x);
        fprintf('   order %d: [b,a] stable = %d\n', n, all(abs(roots(a)) < 1));
        subplot(2,1,1), plot(f, 20*log10(abs(H)+eps), 'Color', cols(i,:), 'LineWidth', 1.2, ...
            'DisplayName', sprintf('order %d', n)), hold on
        subplot(2,1,2), plot(D(k).t(showIdx), y(showIdx), 'Color', cols(i,:), 'DisplayName', sprintf('order %d', n)), hold on
    end
    subplot(2,1,1), xlim([0 min(Fs/2, 3*band(2))]), ylim([-80 5]), grid on, legend show
    xlabel('f (Hz)'), ylabel('|H(f)| (dB)'), title(sprintf('%s: Butterworth band-pass vs order', D(k).label))
    subplot(2,1,2), axis tight, xlabel('time (s)'), title('filtfilt output')
end

%% ========================================================================
%  A4. ICA  (script[7]: FOETAL_ECG.dat, jadeR / fastica)
%  ========================================================================
%  FOETAL_ECG.dat: column 1 = time, columns 2-9 = 8 sensors
if exist(foetalFile, 'file')
    X = load(foetalFile);
    tFoetal = X(:,1)';  ECGdata = X(:,2:end)';
    Fs = 1/median(diff(tFoetal));
    fprintf('\n[A4] %s: %d sensors, %d samples, Fs = %.1f Hz\n', foetalFile, size(ECGdata,1), size(ECGdata,2), Fs);

    figure('Name','A4 - sensors','Color','w');
    stackPlot(tFoetal, ECGdata, 'sensor'), title('FOETAL\_ECG sensor traces')

    % ---- (1) whole set of sensors
    haveJADE = exist('jadeR','file') == 2;
    haveFAST = exist('fastica','file') == 2;
    if haveJADE
        B = jadeR(ECGdata);               % deriving the unmixing matrix (as script[7])
        Sources = B*ECGdata;              % estimating the ICs
        icaMethod = 'JADE';
    else
        Sources = fastica_simple(ECGdata, size(ECGdata,1), 1);
        icaMethod = 'built-in FastICA';
    end
    [rates, ~] = icRates(Sources, Fs);
    figure('Name',['A4 - ICs all sensors (' icaMethod ')'],'Color','w');
    stackPlot(tFoetal, Sources, 'IC', rates), title(['ICs, all 8 sensors - ' icaMethod ' (labels: beats/min)'])
    fprintf('   %s on all sensors - estimated rate of each IC (beats/min):\n   %s\n', icaMethod, mat2str(round(rates)));
    fprintf('   (maternal ECG ~ 70-90 bpm, fetal ECG ~ 120-160 bpm)\n');

    % ---- (2) are the results always the same?
    %  JADE (jadeR) has a FIXED start, sorts the ICs by energy and fixes
    %  their sign -> exactly the same output every run (deterministic).
    %  FastICA starts from a RANDOM matrix -> the same ICs can come out in
    %  a different ORDER and with a different SIGN on every run.
    nRuns = 5;
    if haveJADE
        fprintf('\n   jadeR (course file: fixed start + sorting + sign fixing), %d runs:\n', nRuns);
        for r = 1:nRuns
            evalc('Br = jadeR(ECGdata);');          % evalc hides jadeR's messages
            if r == 1, B1 = Br; end
            fprintf('   jadeR run %d: largest difference from run 1 = %g\n', r, max(abs(Br(:) - B1(:))));
        end
    end

    % ---- (2a) the JADE METHOD itself is not deterministic:
    %  same algorithm, but started from a RANDOM rotation and WITHOUT the
    %  final sorting / sign fixing that jadeR adds.
    fprintf('\n   JADE with a random starting point (no sorting, no sign fixing), %d runs:\n', nRuns);
    evalc('Bref = jade_randinit(ECGdata, 8, 1, false);');
    Sref = Bref*ECGdata;
    for r = 1:nRuns
        Brand = jade_randinit(ECGdata, 8, r, false);
        Sr = Brand*ECGdata;
        C = absCorr(Sref, Sr);  [mt, icOrder] = max(C, [], 2);
        sgn = sign(sum(Sref .* Sr(icOrder,:), 2))';
        fprintf('   run %d: order %s | sign %s | match %s\n', r, mat2str(icOrder'), mat2str(sgn), mat2str(mt', 2));
        if r <= 2
            figure('Name', sprintf('A4 - JADE random start run %d', r), 'Color', 'w');
            stackPlot(tFoetal, Sr, 'IC', icRates(Sr, Fs));
            title(sprintf('JADE, random starting point, run %d (labels: beats/min)', r))
        end
    end
    fprintf('   same random starts, WITH sorting + sign fixing:\n');
    for r = 1:nRuns
        Bs_r = jade_randinit(ECGdata, 8, r, true);
        if r == 1, Bs1 = Bs_r; end
        fprintf('   run %d: largest difference from run 1 = %.2g\n', r, max(abs(Bs_r(:) - Bs1(:))));
    end

    nIC = 3;                                    % as in script[7]: fastica(...,'numOfIC',3)
    fprintf('\n   FastICA, %d runs on the same data (numOfIC = %d):\n', nRuns, nIC);
    for r = 1:nRuns
        rng(r);                                 % a different random start each run
        if haveFAST
            sources_r = fastica(ECGdata, 'numOfIC', nIC, 'verbose', 'off');
        else
            sources_r = fastica_simple(ECGdata, nIC, r);
        end
        if r == 1, ref = sources_r; end
        C = absCorr(ref, sources_r);
        [~, icOrder] = max(C, [], 2);
        sgn = sign(sum(ref .* sources_r(icOrder,:), 2))';
        fprintf('   FastICA run %d: order %s | sign %s | match to run 1 = %s | rates %s bpm\n', ...
            r, mat2str(icOrder'), mat2str(sgn), mat2str(max(C,[],2)', 2), mat2str(round(icRates(sources_r, Fs))));
    end

    % ---- (2b) what DOES change the JADE result: the number of sources m
    if haveJADE
        fprintf('\n   JADE with a different number of sources m (jadeR(X,m)):\n');
        for m = [3 5 8]
            evalc('Bm = jadeR(ECGdata, m);');
            fprintf('   m = %d: IC rates %s bpm\n', m, mat2str(round(icRates(Bm*ECGdata, Fs))));
        end
    end

    % ---- (3) subset of sensors
    subsets = {1:5, 6:8};                     % abdominal only vs thoracic only
    subsetNames   = {'abdominal (1-5)', 'thoracic (6-8)'};
    for s = 1:numel(subsets)
        sub = subsets{s};
        sub = sub(sub <= size(ECGdata,1));
        if haveJADE, evalc('Bs = jadeR(ECGdata(sub,:));'); Ss = Bs*ECGdata(sub,:);
        else,        Ss = fastica_simple(ECGdata(sub,:), numel(sub), 1); end
        rs = icRates(Ss, Fs);
        C  = absCorr(Ss, Sources);
        fprintf('   subset %-16s: IC rates %s bpm | best |corr| with full-set ICs %s\n', ...
            subsetNames{s}, mat2str(round(rs)), mat2str(max(C,[],2)', 2));
        figure('Name',['A4 - ICs subset ' subsetNames{s}],'Color','w');
        stackPlot(tFoetal, Ss, 'IC', rs), title(['ICs from ' subsetNames{s} ' sensors'])
    end
else
    fprintf('\n[A4] %s not found - skipping the script[7] part.\n', foetalFile);
end

% --- Extra: controlled demo with known sources
%  EEG, HR and ECG are mixed into 3 virtual sensors; since the true
%  sources are known, the ICA result can be scored.
runBSSdemo = true;
if runBSSdemo
    FsC = max([D.Fs]);
    dur = min(min([D.N] ./ [D.Fs]), 120);         % at most 120 s
    L   = floor(dur*FsC);  tc = (0:L-1)'/FsC;
    Ssrc = zeros(3, L);
    for k = 1:3
        sk = interp1(D(k).t, detrend(D(k).x1), tc, 'linear', 'extrap');
        Ssrc(k,:) = (sk - mean(sk))/std(sk);
    end
    rng(0);  A = rand(3) + 0.5*eye(3);  Xmix = A*Ssrc;
    fprintf('\n[A4-demo] EEG, HR, ECG mixed into 3 virtual sensors (%.0f s at %g Hz)\n', dur, FsC);
    for r = 1:5
        Se = fastica_simple(Xmix, 3, r);
        C  = absCorr(Se, Ssrc);  [best, bestSrc] = max(C, [], 2);
        fprintf('   run %d: IC->source %s | |corr| %s\n', r, mat2str(bestSrc'), mat2str(best', 3));
    end
    Se = fastica_simple(Xmix(1:2,:), 2, 1);
    fprintf('   only 2 sensors for 3 sources: |corr| with true sources (rows IC, cols EEG/HR/ECG)\n');
    disp(absCorr(Se, Ssrc));
end

%% ========================================================================
%  B1. LEAST INFORMATIVE SENSOR (epilepsy worked example)
%  ========================================================================
% Data: 8 seizures, pre-ictal and ictal, 76 sensors x 4000 samples, Fs = 400 Hz
% Needs: Statistics and Machine Learning Toolbox (classify)
%        Bioinformatics Toolbox (rankfeatures) 
fprintf('\n=================== PART B ===================\n');
for i = 1:8
    ICTAL_DATA(:,:,i) = load(sprintf('sz%d_ict.dat', i));
    PRE_DATA(:,:,i)   = load(sprintf('sz%d_pre.dat', i));
end
FsB = 400; [Nsensors, Ntime] = size(ICTAL_DATA(:,:,1));
GROUP = [ones(1,8), zeros(1,8)];          % 1 = ictal, 0 = pre-ictal

% ---- Hjorth descriptors for every sensor and event (same as the worked example)
H_FEATURES_PRE = []; H_FEATURES_ICTAL = [];
for i_event = 1:8
    Xpre = PRE_DATA(:,:,i_event);
    Sensor_Activity = var(Xpre,[],2); DIFF1 = diff(Xpre,1,2); DIFF2 = diff(Xpre,2,2);
    Sensor_Mobility = std(DIFF1,[],2)./std(Xpre,[],2);
    Sensor_Complexity = (std(DIFF2,[],2)./std(DIFF1,[],2))./Sensor_Mobility;
    H_FEATURES_PRE(:,:,i_event) = [Sensor_Activity Sensor_Mobility Sensor_Complexity];
    Xict = ICTAL_DATA(:,:,i_event);
    Sensor_Activity = var(Xict,[],2); DIFF1 = diff(Xict,1,2); DIFF2 = diff(Xict,2,2);
    Sensor_Mobility = std(DIFF1,[],2)./std(Xict,[],2);
    Sensor_Complexity = (std(DIFF2,[],2)./std(DIFF1,[],2))./Sensor_Mobility;
    H_FEATURES_ICTAL(:,:,i_event) = [Sensor_Activity Sensor_Mobility Sensor_Complexity];
end
AFVs = []; for ii = 1:76, AFVs = [AFVs, squeeze(H_FEATURES_ICTAL(ii,:,:))']; end   % ICTAL
BFVs = []; for ii = 1:76, BFVs = [BFVs, squeeze(H_FEATURES_PRE(ii,:,:))'];   end   % PRE-ICTAL
XX_H = [AFVs; BFVs]';                     % 228 Hjorth features (3 per sensor) x 16
% columns of XX: 1-8 = ictal of seizures 1-8, 9-16 = pre-ictal of seizures 1-8

% ---- SPLIT THE DATA BEFORE TRAINING
% by seizure, so that the pre-ictal and ictal recording of a seizure are
% always on the same side. Everything that uses the labels (ranking,
% choice of sensor/features, training) is done on the training set only.
trainSz = 1:6;  testSz = 7:8;
TR = [trainSz, 8+trainSz];  TE = [testSz, 8+testSz];
folds = {[1 2], [3 4], [5 6], [7 8]};     % 4-fold cross-validation by seizure
fprintf('\n[B] training set: seizures %s (%d examples) | test set: seizures %s (%d examples)\n', ...
    mat2str(trainSz), numel(TR), mat2str(testSz), numel(TE));
fprintf('[B] 4-fold cross-validation: each time 2 seizures (4 examples) are held out for testing\n');

% ---- score every feature, then every sensor (TRAINING SET ONLY)
[RANK_H, Z_H] = rankfeatures(XX_H(:,TR), GROUP(TR), 'criterion', 'ttest');
Zs = reshape(Z_H, 3, 76);                 % rows: Activity, Mobility, Complexity
sensor_score = max(Zs, [], 1);            % the best a sensor can offer
[~, best_sensor]  = max(sensor_score);
[~, worst_sensor] = min(sensor_score);
tcrit = tinv(0.975, numel(TR)-2);
fprintf('\n[B1] (training set) most informative sensor : %d | |t| Activity, Mobility, Complexity = %s\n', best_sensor, mat2str(Zs(:,best_sensor)', 4));
fprintf('[B1] (training set) least informative sensor: %d | |t| Activity, Mobility, Complexity = %s\n', worst_sensor, mat2str(Zs(:,worst_sensor)', 3));
fprintf('[B1] |t| for p = 0.05 with %d training examples (%d degrees of freedom): %.2f\n', numel(TR), numel(TR)-2, tcrit);

figure('Name','B1 - sensor scores','Color','w'), bar(sensor_score, 'FaceColor', [.6 .6 .6]), hold on
bar(best_sensor, sensor_score(best_sensor), 'r'), bar(worst_sensor, sensor_score(worst_sensor), 'b')
yline(tcrit, '--k', 'p = 0.05');
xlabel('sensor no'), ylabel('best |t| of its 3 Hjorth features'), xlim([0 77])
title(sprintf('Sensor informativeness, training set (red: sensor %d, blue: sensor %d)', best_sensor, worst_sensor))

% ---- train on the training set, test on the test set (+ 4-fold by seizure)
hjorthNames = {'Activity','Mobility','Complexity'};
fprintf('\n[B1] classification (LDA), features chosen on training data   test set | 4-fold CV\n');
[accT, ~, predT] = cv_seizure(XX_H, 3, XX_H, 3, GROUP, 'worst', 0, {testSz});
[accC, chosen]   = cv_seizure(XX_H, 3, XX_H, 3, GROUP, 'worst', 0, folds);
fprintf('     least informative sensor, 3 Hjorth features   %5.1f %% | %5.1f %%   (sensor chosen in each fold: %s)\n', 100*accT, 100*accC, mat2str(chosen));
fprintf('        test set: true %s, predicted %s (1 = ictal)\n', mat2str(GROUP(TE)), mat2str(predT(TE)));
for a = 1:3
    accT = cv_seizure(XX_H, 3, XX_H, 3, GROUP, 'worst', a, {testSz});
    accC = cv_seizure(XX_H, 3, XX_H, 3, GROUP, 'worst', a, folds);
    fprintf('     least informative sensor, %-10s only       %5.1f %% | %5.1f %%\n', hjorthNames{a}, 100*accT, 100*accC);
end
accT = cv_seizure(XX_H, 3, XX_H, 3, GROUP, 'best', 0, {testSz});
[accC, chosenB] = cv_seizure(XX_H, 3, XX_H, 3, GROUP, 'best', 0, folds);
fprintf('     most informative sensor, 3 Hjorth features    %5.1f %% | %5.1f %%   (sensor chosen in each fold: %s)\n', 100*accT, 100*accC, mat2str(chosenB));
accT = cv_seizure(XX_H, 3, XX_H, 3, GROUP, 'top', 5, {testSz});
accC = cv_seizure(XX_H, 3, XX_H, 3, GROUP, 'top', 5, folds);
fprintf('     top 5 Hjorth features (worked example)        %5.1f %% | %5.1f %%\n', 100*accT, 100*accC);

% ---- figures: Hjorth features and traces of the two sensors (o = training, filled = test)
figure('Name','B1 - features best vs worst','Color','w')
for r = 1:2
    if r == 1, sId = best_sensor; lab = 'most informative'; else, sId = worst_sensor; lab = 'least informative'; end
    for a = 1:3
        v = XX_H((sId-1)*3 + a, :);
        subplot(2,3,3*(r-1)+a), hold on
        plot(ones(1,6), v(8+trainSz), 'ko', 2*ones(1,6), v(trainSz), 'r^')
        plot(ones(1,2), v(8+testSz), 'ks', 'MarkerFaceColor', 'k'), plot(2*ones(1,2), v(testSz), 'rs', 'MarkerFaceColor', 'r')
        if a == 1, set(gca,'YScale','log'), end
        xlim([0.5 2.5]), set(gca,'XTick',[1 2],'XTickLabel',{'pre-ictal','ictal'}), box on
        title(sprintf('sensor %d (%s)\n%s: |t| = %.2f', sId, lab, hjorthNames{a}, Zs(a,sId)))
    end
end
tB = (0:Ntime-1)/FsB;
figure('Name','B1 - traces seizure 1','Color','w')
subplot(2,1,1), plot(tB, PRE_DATA(best_sensor,:,1), 'k', tB, ICTAL_DATA(best_sensor,:,1), 'r')
title(sprintf('sensor %d, seizure 1', best_sensor)), legend('pre-ictal','ictal'), axis tight
subplot(2,1,2), plot(tB, PRE_DATA(worst_sensor,:,1), 'k', tB, ICTAL_DATA(worst_sensor,:,1), 'r')
title(sprintf('sensor %d, seizure 1', worst_sensor)), xlabel('time (s)'), axis tight

%% ========================================================================
%  B2. PSD FEATURES INSTEAD OF HJORTH DESCRIPTORS
%  ========================================================================
% Welch: 1-s Hamming windows (400 samples), 50% overlap -> 1 Hz resolution.
% Features: log10 of the power in 6 bands for every sensor. 
bands = [1 4; 4 8; 8 13; 13 30; 30 80; 80 150];
bandNames = {'delta','theta','alpha','beta','low gamma','high gamma'};
nB = size(bands,1);
P_FEATURES_PRE = []; P_FEATURES_ICTAL = [];
for i_event = 1:8
    [pxx_pre, fB] = pwelch(PRE_DATA(:,:,i_event)',   hamming(400), 200, 400, FsB);  % 201 x 76
    [pxx_ict, fB] = pwelch(ICTAL_DATA(:,:,i_event)', hamming(400), 200, 400, FsB);
    for b = 1:nB
        sel = fB >= bands(b,1) & fB < bands(b,2) & ~(fB >= 58 & fB <= 62);
        P_FEATURES_PRE(:,b,i_event)   = log10(trapz(fB(sel), pxx_pre(sel,:)))';
        P_FEATURES_ICTAL(:,b,i_event) = log10(trapz(fB(sel), pxx_ict(sel,:)))';
    end
end
AFVs = []; for ii = 1:76, AFVs = [AFVs, squeeze(P_FEATURES_ICTAL(ii,:,:))']; end
BFVs = []; for ii = 1:76, BFVs = [BFVs, squeeze(P_FEATURES_PRE(ii,:,:))'];   end
XX_P = [AFVs; BFVs]';                     % 456 PSD features (6 per sensor) x 16

% ---- ranking on the TRAINING SET ONLY
[RANK_P, Z_P] = rankfeatures(XX_P(:,TR), GROUP(TR), 'criterion', 'ttest');
Zp = reshape(Z_P, nB, 76);
fprintf('\n[B2] top 5 PSD features (training set):\n');
for k = 1:5
    s = ceil(RANK_P(k)/nB); b = RANK_P(k) - (s-1)*nB;
    fprintf('   %d. sensor %2d, %-10s |t| = %.2f\n', k, s, bandNames{b}, Z_P(RANK_P(k)));
end
fprintf('[B2] largest |t| per band (training set):\n');
for b = 1:nB
    [mx, sb] = max(Zp(b,:));
    fprintf('   %-10s %6.2f (sensor %d)\n', bandNames{b}, mx, sb);
end
fprintf('[B2] features with |t| > 3 (training set): PSD %d of %d (%.0f %%), Hjorth %d of %d (%.0f %%)\n', ...
    sum(Z_P > 3), numel(Z_P), 100*mean(Z_P > 3), sum(Z_H > 3), numel(Z_H), 100*mean(Z_H > 3));

[~, worst_psd] = min(max(Zp, [], 1));
[mxW, bW] = max(Zp(:, worst_sensor));
fprintf('\n[B2] classification (LDA), features chosen on training data   test set | 4-fold CV\n');
accT = cv_seizure(XX_H, 3, XX_H, 3, GROUP, 'top', 5, {testSz});   accC = cv_seizure(XX_H, 3, XX_H, 3, GROUP, 'top', 5, folds);
fprintf('     Hjorth, top 5                                 %5.1f %% | %5.1f %%\n', 100*accT, 100*accC);
accT = cv_seizure(XX_P, nB, XX_P, nB, GROUP, 'top', 5, {testSz}); accC = cv_seizure(XX_P, nB, XX_P, nB, GROUP, 'top', 5, folds);
fprintf('     PSD, top 5                                    %5.1f %% | %5.1f %%\n', 100*accT, 100*accC);
accT = cv_seizure(XX_H, 3, XX_H, 3, GROUP, 'worst', 0, {testSz}); accC = cv_seizure(XX_H, 3, XX_H, 3, GROUP, 'worst', 0, folds);
fprintf('     least informative Hjorth sensor, Hjorth (3)   %5.1f %% | %5.1f %%\n', 100*accT, 100*accC);
accT = cv_seizure(XX_H, 3, XX_P, nB, GROUP, 'worst', 0, {testSz}); accC = cv_seizure(XX_H, 3, XX_P, nB, GROUP, 'worst', 0, folds);
fprintf('     least informative Hjorth sensor, PSD (6)      %5.1f %% | %5.1f %%   (sensor %d, best band: %s, |t| = %.2f)\n', 100*accT, 100*accC, worst_sensor, bandNames{bW}, mxW);
accT = cv_seizure(XX_P, nB, XX_P, nB, GROUP, 'worst', 0, {testSz}); [accC, chosenP] = cv_seizure(XX_P, nB, XX_P, nB, GROUP, 'worst', 0, folds);
fprintf('     least informative PSD sensor, PSD (6)         %5.1f %% | %5.1f %%   (sensor %d; chosen in each fold: %s)\n', 100*accT, 100*accC, worst_psd, mat2str(chosenP));
accT = cv_seizure(XX_P, nB, XX_H, 3, GROUP, 'worst', 0, {testSz}); accC = cv_seizure(XX_P, nB, XX_H, 3, GROUP, 'worst', 0, folds);
fprintf('     least informative PSD sensor, Hjorth (3)      %5.1f %% | %5.1f %%\n', 100*accT, 100*accC);

% ---- figures: PSD of the best and weakest sensors, and |t| maps (training set)
best_psd = ceil(RANK_P(1)/nB);
figure('Name','B2 - PSD best and weakest sensor','Color','w')
sens = [best_psd worst_sensor];
for j = 1:2
    subplot(1,2,j), hold on
    for i_event = 1:8
        [pp, fB]  = pwelch(PRE_DATA(sens(j),:,i_event),   hamming(400), 200, 400, FsB);
        [pic, fB] = pwelch(ICTAL_DATA(sens(j),:,i_event), hamming(400), 200, 400, FsB);
        h1 = plot(fB, pp, 'k'); h2 = plot(fB, pic, 'r');
    end
    set(gca,'YScale','log'), xlim([0 150]), xlabel('f (Hz)'), ylabel('PSD')
    legend([h1 h2], {'pre-ictal (8 events)','ictal (8 events)'}), title(sprintf('sensor %d', sens(j)))
end
figure('Name','B2 - |t| maps','Color','w')
subplot(2,1,1), imagesc(Zs), colorbar, set(gca,'YTick',1:3,'YTickLabel',hjorthNames)
title('|t| of Hjorth features for each sensor (training set)')
subplot(2,1,2), imagesc(Zp), colorbar, set(gca,'YTick',1:nB,'YTickLabel',bandNames)
title('|t| of PSD band-power features for each sensor (training set)'), xlabel('sensor no')

%% ========================================================================
%  LOCAL FUNCTIONS 
%  ========================================================================
function sig = loadSignal(file, FsCfg, fsInterp, cellVar, cellIdx)

    S  = load(file);  fn = fieldnames(S);
    fprintf('%s contains: %s\n', file, strjoin(fn', ', '));
    sig.Fs = FsCfg;  sig.interpolated = false;
    fsNames = {'fs','Fs','FS','srate','Srate','SampleRate','sampling_rate','fsamp','sf'};
    for i = 1:numel(fn)
        if any(strcmp(fn{i}, fsNames)) && isscalar(S.(fn{i})), sig.Fs = double(S.(fn{i})); end
    end
    % data stored as a cell array: take one cell
    if nargin >= 4 && ~isempty(cellVar)
        c = S.(cellVar);  sig.x = double(c{cellIdx}(:));
        if isfield(S, 'pnames'), bestSrc = S.pnames{cellIdx}; else, bestSrc = sprintf('#%d', cellIdx); end
        sig.info = sprintf('%s{%d} = %s', cellVar, cellIdx, bestSrc);
        return
    end
    % look for a time vector + a signal of the same length
    tName = ''; yName = '';
    for i = 1:numel(fn)
        v = S.(fn{i});
        if isnumeric(v) && isvector(v) && numel(v) > 10 && strncmpi(fn{i}, 't', 1) && all(diff(v(:)) > 0)
            for j = 1:numel(fn)
                w = S.(fn{j});
                if j ~= i && isnumeric(w) && numel(w) == numel(v), tName = fn{i}; yName = fn{j}; end
            end
        end
    end
    if ~isempty(tName)
        t = double(S.(tName)(:));  y = double(S.(yName)(:));
        dt = diff(t);
        if std(dt)/mean(dt) > 0.01            % irregular -> interpolate (script[2])
            ts = 1/fsInterp;
            timeaxis = ceil(t(1)):ts:floor(t(end));
            sig.x  = interp1(t, y, timeaxis)';
            sig.Fs = fsInterp;  sig.interpolated = true;
            sig.info = sprintf('"%s" vs "%s", non-uniform -> interp1 at %g Hz', yName, tName, fsInterp);
        else
            sig.x  = y;  sig.Fs = 1/median(dt);
            sig.info = sprintf('"%s" with time vector "%s"', yName, tName);
        end
    else
        [sig.x, name] = getMainVar(S);
        sig.info = sprintf('"%s"', name);
    end
    if size(sig.x,1) < size(sig.x,2), sig.x = sig.x.'; end   % samples along rows
end

function [x, name] = getMainVar(S)
% largest numeric variable in a loaded struct, as a column / samples x ch
    fn = fieldnames(S);  name = '';  n = 0;
    for i = 1:numel(fn)
        v = S.(fn{i});
        if isnumeric(v) && numel(v) > n, name = fn{i}; n = numel(v); end
    end
    x = double(S.(name));
    if isvector(x), x = x(:); end
    if size(x,1) < size(x,2), x = x.'; end
end

function P = bandPow(f, pxx, band)
    sel = f >= band(1) & f <= band(2);
    if nnz(sel) < 2, P = NaN; else, P = trapz(f(sel), pxx(sel)); end
end

function fp = pkInBand(f, pxx, band)
    sel = f >= band(1) & f <= band(2);  fb = f(sel);
    [~, i] = max(pxx(sel));  fp = fb(i);
end

function [H, f] = sosResponse(sos, n, Fs)
% frequency response of second-order sections (= freqz(sos,n,Fs))
    f = (0:n-1)' * (Fs/2) / n;  z = exp(-1i*2*pi*f/Fs);  H = ones(n,1);
    for s = 1:size(sos,1)
        H = H .* (sos(s,1) + sos(s,2)*z + sos(s,3)*z.^2) ./ (sos(s,4) + sos(s,5)*z + sos(s,6)*z.^2);
    end
end

function C = absCorr(A, B)
% |correlation| between rows of A and rows of B (no toolbox needed)
    A = A - mean(A,2);  B = B - mean(B,2);
    A = A ./ sqrt(sum(A.^2,2));  B = B ./ sqrt(sum(B.^2,2));
    C = abs(A*B');
end

function [rates, T] = icRates(S, Fs)
% heart-beat rate (beats/min) of each component from the autocorrelation
% of its rectified signal: first strong peak at lags of 0.27-1.5 s
% (= 40-220 bpm). Noise components give meaningless values.
    nC = size(S,1);  rates = zeros(1,nC);  T = zeros(1,nC);
    lags = round(0.27*Fs):round(1.5*Fs);
    for c = 1:nC
        e = abs(S(c,:));  e = e - mean(e);  n = numel(e);
        r = real(ifft(abs(fft(e, 2^nextpow2(2*n))).^2));  r = r / r(1);
        rl = r(lags + 1);
        isPk = [false, rl(2:end-1) > rl(1:end-2) & rl(2:end-1) >= rl(3:end), false];
        pk = find(isPk & rl >= 0.8*max(rl(isPk | false(size(rl))) ), 1);
        if isempty(pk), [~, pk] = max(rl); end
        T(c) = lags(pk)/Fs;  rates(c) = 60/T(c);
    end
end

function stackPlot(t, X, prefix, rates)
    nC = size(X,1);  off = 0;  hold on
    Xn = X ./ (max(abs(X),[],2) + eps);
    for c = 1:nC
        plot(t, Xn(c,:) - 2.2*(c-1), 'k');
    end
    if nargin < 4
        lab = arrayfun(@(c) sprintf('%s%d', prefix, c), nC:-1:1, 'UniformOutput', false);
    else
        lab = arrayfun(@(c) sprintf('%s%d (%.0f)', prefix, c, rates(c)), nC:-1:1, 'UniformOutput', false);
    end
    set(gca, 'YTick', -2.2*(nC-1:-1:0) + off, 'YTickLabel', lab);
    xlabel('time (s)'), axis tight
end

function [S, A, W] = fastica_simple(X, nComp, seed)
% Minimal symmetric FastICA (tanh). X: sensors x samples.
    rng(seed);
    X = X - mean(X, 2);
    [E, Dg] = eig(cov(X'));
    [d, idx] = sort(diag(Dg), 'descend');
    E = E(:, idx(1:nComp));  d = d(1:nComp);
    V = diag(1 ./ sqrt(d)) * E';
    Z = V * X;
    W = orth(randn(nComp));                     % random start
    for it = 1:1000
        Wold = W;
        G = tanh(W * Z);
        W = (G * Z') / size(Z,2) - diag(mean(1 - G.^2, 2)) * W;
        [U, ~, Vv] = svd(W);  W = U * Vv';
        if max(abs(abs(diag(W * Wold')) - 1)) < 1e-7, break; end
    end
    W = W * V;  S = W * X;  A = pinv(W);
end

function locs = rPeaks(x, thr, minDist)
% local maxima above thr, at least minDist samples apart (largest kept)
    x = x(:);
    cand = find(x(2:end-1) > x(1:end-2) & x(2:end-1) >= x(3:end) & x(2:end-1) > thr) + 1;
    [~, ord] = sort(x(cand), 'descend');  keep = false(size(cand));  taken = [];
    for i = ord'
        if all(abs(cand(i) - taken) >= minDist), keep(i) = true; taken(end+1) = cand(i); end %#ok<AGROW>
    end
    locs = cand(keep);
end

function B = jade_randinit(X, m, seed, doSort)
% JADE (Cardoso, jadeR v1.5 algorithm) with a RANDOM initial rotation.
% doSort = true  -> sort rows by energy and fix signs, as jadeR does
% doSort = false -> keep the order/sign the optimisation happens to end in
    rng(seed);
    [n, T] = size(X);
    X = X - mean(X, 2) * ones(1, T);
    [U, D] = eig((X*X')/T);  [puiss, k] = sort(diag(D));
    rangeW = n-m+1:n;  scales = sqrt(puiss(rangeW));
    W  = diag(1./scales) * U(1:n, k(rangeW))';
    iW = U(1:n, k(rangeW)) * diag(scales);
    X = W*X;
    % cumulant matrices (same as jadeR)
    nbcm = (m*(m+1))/2;  CM = zeros(m, m*nbcm);  R = eye(m);  scale = ones(m,1)/T;
    Range = 1:m;
    for im = 1:m
        Xim = X(im,:);
        CM(:,Range) = ((scale*(Xim.*Xim)) .* X) * X' - R - 2*R(:,im)*R(:,im)';  Range = Range + m;
        for jm = 1:im-1
            Xjm = X(jm,:);
            CM(:,Range) = sqrt(2) * (((scale*(Xim.*Xjm)) .* X) * X' - R(:,im)*R(:,jm)' - R(:,jm)*R(:,im)');
            Range = Range + m;
        end
    end
    % RANDOM starting rotation (jadeR uses a fixed one here)
    [V, ~] = qr(randn(m));
    for u = 1:m:m*nbcm, CM(:,u:u+m-1) = CM(:,u:u+m-1)*V; end
    CM = V'*CM;
    % joint diagonalisation by Givens rotations (same as jadeR)
    seuil = 1/sqrt(T)/100;  encore = 1;
    while encore
        encore = 0;
        for p = 1:m-1
            for q = p+1:m
                Ip = p:m:m*nbcm;  Iq = q:m:m*nbcm;
                g = [CM(p,Ip)-CM(q,Iq); CM(p,Iq)+CM(q,Ip)];  gg = g*g';
                ton = gg(1,1)-gg(2,2);  toff = gg(1,2)+gg(2,1);
                theta = 0.5*atan2(toff, ton+sqrt(ton*ton+toff*toff));
                if abs(theta) > seuil
                    encore = 1;  c = cos(theta);  s = sin(theta);  G = [c -s; s c];
                    pair = [p; q];
                    V(:,pair) = V(:,pair)*G;  CM(pair,:) = G'*CM(pair,:);
                    CM(:,[Ip Iq]) = [c*CM(:,Ip)+s*CM(:,Iq), -s*CM(:,Ip)+c*CM(:,Iq)];
                end
            end
        end
    end
    B = V'*W;
    if doSort                                   % jadeR's post-processing
        A = iW*V;  [~, keys] = sort(sum(A.*A));
        B = B(keys,:);  B = B(m:-1:1,:);
        B = diag(sign(sign(B(:,1))+0.1)) * B;
    end
end

function [acc, chosen, pred] = cv_seizure(XXsel, kSel, XXcls, kCls, g, mode, a, folds)
% Train/test by seizure. For every fold: the seizures in the fold are the
% test set, the other seizures the training set. Ranking (t-test), the
% choice of sensor/features and the LDA training use the training set only.
%   XXsel/kSel : features used to rank and choose (k features per sensor)
%   XXcls/kCls : features given to the classifier
%   mode 'worst' / 'best' : all kCls features of the least / most
%                           informative sensor (a > 0: only feature a)
%   mode 'top'            : the a best-ranked features
    pred = nan(1, numel(g));  chosen = zeros(1, numel(folds));
    for f = 1:numel(folds)
        te = [folds{f}, 8 + folds{f}];
        tr = setdiff(1:16, te);
        [R, Z] = rankfeatures(XXsel(:,tr), g(tr), 'criterion', 'ttest');
        score = max(reshape(Z, kSel, []), [], 1);
        switch mode
            case 'worst', [~, s] = min(score); feats = (s-1)*kCls + (1:kCls);
            case 'best',  [~, s] = max(score); feats = (s-1)*kCls + (1:kCls);
            case 'top',   s = 0; feats = R(1:a);
        end
        if a > 0 && ~strcmp(mode, 'top'), feats = feats(a); end
        chosen(f) = s;
        C = classify(XXcls(feats,te)', XXcls(feats,tr)', g(tr));
        pred(te) = C(:)';
    end
    tested = ~isnan(pred);
    acc = mean(pred(tested) == g(tested));
end