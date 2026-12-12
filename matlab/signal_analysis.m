% EngineSense - Module 2: Simple Time-Series & Signal Analysis
% Run this script from inside the matlab/ folder in MATLAB.
% Input file: engine_1_sample.csv (exported by notebooks/02_time_series.ipynb)

clear; clc; close all;

% 1. Load Engine 1 sensor readings
data = readtable('engine_1_sample.csv');
cycle = data.cycle;
s4_temp = data.s4;     % T50: LPT exhaust temperature (R)
s11_press = data.s11;  % Ps30: HPC static pressure (psia)

% 2. Smooth noisy cycle-to-cycle readings with moving averages
s4_smooth5 = movmean(s4_temp, 5);
s4_smooth15 = movmean(s4_temp, 15);
s11_smooth5 = movmean(s11_press, 5);

% 3. Check overall trend slope using a simple linear fit
p_s4 = polyfit(cycle, s4_temp, 1);
p_s11 = polyfit(cycle, s11_press, 1);

fprintf('Engine 1 total cycles: %d\n', length(cycle));
fprintf('s4 (T50 exhaust temp) trend slope: %.4f per cycle\n', p_s4(1));
fprintf('s11 (Ps30 pressure) trend slope:   %.5f per cycle\n', p_s11(1));

% Compare first 30 cycles (healthy baseline) vs last 30 cycles (pre-failure)
early_s4 = mean(s4_temp(1:30));
late_s4 = mean(s4_temp(end-29:end));
early_s11 = mean(s11_press(1:30));
late_s11 = mean(s11_press(end-29:end));

fprintf('s4 shift (last 30 vs first 30):  +%.2f\n', late_s4 - early_s4);
fprintf('s11 shift (last 30 vs first 30): +%.3f\n', late_s11 - early_s11);

% 4. Simple FFT check on detrended s4 to separate slow drift from noise
s4_detrend = detrend(s4_temp);
n = length(s4_detrend);
Y = fft(s4_detrend);
P2 = abs(Y / n);
P1 = P2(1:floor(n/2)+1);
P1(2:end-1) = 2 * P1(2:end-1);
freqs = (0:floor(n/2)) / n;  % cycles^-1 (sampling rate = 1 sample/cycle)

% 5. Plot smoothed trends and FFT spectrum
figure('Name', 'EngineSense - MATLAB Signal Analysis', 'Position', [100 100 950 600]);

subplot(3, 1, 1);
plot(cycle, s4_temp, 'Color', [0.7 0.7 0.7]); hold on;
plot(cycle, s4_smooth5, 'b', 'LineWidth', 1.3);
plot(cycle, s4_smooth15, 'r', 'LineWidth', 1.8);
title('Engine 1 - Exhaust Temperature (s4 / T50) Smoothing');
xlabel('Cycle'); ylabel('Temperature (R)');
legend('Raw', '5-cycle movmean', '15-cycle movmean', 'Location', 'northwest');
grid on;

subplot(3, 1, 2);
plot(cycle, s11_press, 'Color', [0.7 0.7 0.7]); hold on;
plot(cycle, s11_smooth5, 'b', 'LineWidth', 1.5);
title('Engine 1 - HPC Static Pressure (s11 / Ps30)');
xlabel('Cycle'); ylabel('Pressure (psia)');
legend('Raw', '5-cycle movmean', 'Location', 'northwest');
grid on;

subplot(3, 1, 3);
plot(freqs, P1, 'k', 'LineWidth', 1.2);
title('FFT Amplitude Spectrum of Detrended s4 (1 sample/cycle)');
xlabel('Frequency (cycles^{-1})'); ylabel('|P1(f)|');
grid on;
