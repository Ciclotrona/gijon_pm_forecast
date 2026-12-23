clc
clear all
close all

rng("shuffle")   % semilla aleatoria

%% ================= CONFIGURACIÓN BÁSICA ======================
file          = 'AEMET_red.xlsx';

% Horizonte de predicción en horas (1h, 2h, 3h, ...)
H = 1;                 % <-- AQUÍ CAMBIAS EL HORIZONTE

% Nº de retardos de PM como entrada
N_LAGS_PM = 7;         % n, n-1, ..., n-7

% ¿Qué contaminante quieres predecir?
%   'PM25'  -> usa columna F (PM2.5)
%   'PM10'  -> usa columna E (PM10)
POLLUTANT = 'PM25';    % <-- CAMBIA A 'PM10' SI QUIERES

% Rango de filas (todas las hojas tienen mismo nº de filas)
fila_ini = 2;
fila_fin = 23000;       % ajusta a lo que tengas

% Hojas
sheet_Gijon   = 'Gijón';
sheet_Ronzon  = 'Ronzón';
sheet_Aire    = 'Calidad Aire (LA)';

% Columnas (letras) según tu Excel
col_Tiempo    = 'A';   % no la usamos ahora, pero la dejo por claridad
col_TempAE    = 'D';   % Gijón / Ronzón
col_HumAE     = 'F';   % humedad
col_VientoAE  = 'H';   % velocidad viento
col_DirVAE    = 'I';   % dirección viento
col_DeltaT    = 'K';   % Inversión: ΔT

% PM en Calidad Aire (LA)
switch upper(POLLUTANT)
    case 'PM25'
        col_PM = 'F';          % PM2.5 (µg/m3)
    case 'PM10'
        col_PM = 'E';          % PM10 (µg/m3)
    otherwise
        error('POLLUTANT debe ser ''PM25'' o ''PM10''');
end

%% ================= LECTURA + NORMALIZACIÓN ===================
% Todas las funciones devuelven vector fila normalizado en [0,1]
% y la versión sin normalizar (por si luego quieres desnormalizar).

% Temperaturas
[TempGijon_norm, settings_TG, TempGijon] = ...
    leer_y_normalizar(file, sheet_Gijon,  col_TempAE, fila_ini, fila_fin);

[TempRonzon_norm, settings_TR, TempRonzon] = ...
    leer_y_normalizar(file, sheet_Ronzon, col_TempAE, fila_ini, fila_fin);

% Humedad, viento y dirección en Gijón
[HumRonzon_norm,   settings_H,  HumRonzon]   = ...
    leer_y_normalizar(file, sheet_Gijon, col_HumAE,    fila_ini, fila_fin);

[VientoRonzon_norm, settings_V, VientoRonzon] = ...
    leer_y_normalizar(file, sheet_Gijon, col_VientoAE, fila_ini, fila_fin);

[DirVRonzon_norm,  settings_DV, DirVRonzon]  = ...
    leer_y_normalizar(file, sheet_Gijon, col_DirVAE,   fila_ini, fila_fin);

% Inversión térmica ΔT
[DeltaT_norm,      settings_DT, DeltaT]      = ...
    leer_y_normalizar(file, sheet_Gijon,      col_DeltaT, fila_ini, fila_fin);

% Serie de PM (salida + lags como entrada)
[PM_norm,          settings_PM, PM]         = ...
    leer_y_normalizar(file, sheet_Aire,    col_PM,      fila_ini, fila_fin);

N_total = numel(PM);   % nº de horas útiles de datos

%% ================= CONSTRUCCIÓN X(t) / Y(t+H) =================
% Para cada instante t usaremos como entrada:
%   - Temp Gijón (t)
%   - Temp Ronzón (t)
%   - ΔT (t)
%   - Humedad Ronzón (t)
%   - Viento Ronzón (t)
%   - DirV Ronzón (t)
%   - PM(t), PM(t-1), ..., PM(t-N_LAGS_PM+1)
% y la salida será:
%   - PM(t+H)

% El primer índice de t que podemos usar es:
t_min = 1 + (N_LAGS_PM - 1);
% El último debe permitir t+H <= N_total
t_max = N_total - H;

N_samples = t_max - t_min + 1;

% Nº de entradas:
N_features = 6 + N_LAGS_PM;   % 6 meteo + lags PM

X = zeros(N_features, N_samples);
Y = zeros(1,           N_samples);

col = 1;
for t = t_min:t_max

    % ---- Lags de PM (normalizados) ----
    % PM(t), PM(t-1), ..., PM(t-N_LAGS_PM+1)
    lags_PM = PM_norm(t:-1:(t-N_LAGS_PM+1));

    % ---- Vector de entrada en t ----
    x_t = [ ...
        TempGijon_norm(t); ...
        TempRonzon_norm(t); ...
        DeltaT_norm(t); ...
        HumRonzon_norm(t); ...
        VientoRonzon_norm(t); ...
        DirVRonzon_norm(t); ...
        lags_PM(:) ...
    ];

    X(:, col) = x_t;

    % ---- Salida deseada en t+H (PM normalizada) ----
    Y(1, col) = PM(t + H);

    col = col + 1;
end

%% ========== DIVISIÓN TRAIN / VAL / TEST =================
% Usamos proporciones sobre N_samples y mantenemos el orden temporal

N = size(X, 2);   % nº de muestras (columnas)

porc_train = 0.70;
porc_val   = 0.15;
% porc_test = 0.15;  % el resto

INDEX_TRAINING = floor(porc_train * N);
INDEX_VALID    = floor((porc_train + porc_val) * N);

% Entradas: pasamos a [muestras x variables]
X_train = X(:, 1:INDEX_TRAINING).';
X_val   = X(:, INDEX_TRAINING+1:INDEX_VALID).';
X_test  = X(:, INDEX_VALID+1:end).';

% Salidas: vector columna
Y_train = Y(1, 1:INDEX_TRAINING).';
Y_val   = Y(1, INDEX_TRAINING+1:INDEX_VALID).';
Y_test  = Y(1, INDEX_VALID+1:end).';

% Para que encaje con tu código antiguo:
datos_entrada      = X_train;
datos_entrada_val  = X_val;
datos_entrada_test = X_test;

datos_pm_train = Y_train;
datos_pm_valid = Y_val;
datos_pm_test  = Y_test;

numero_total_datos = numel(Y);                      % total muestras
numero_datos       = size(datos_entrada, 1);        % train
numero_entradas    = size(datos_entrada, 2);        % nº features
numero_salidas     = 1;

%% ================ CONFIGURACIÓN DE LA RED NEURONAL =============
Neuronas_capa_oculta  = 15;
Neuronas_capa_oculta2 = 15;
Neuronas_capa_oculta3 = 15;

% Inicialización He
He = @(fan_in, fan_out) randn(fan_in, fan_out) * sqrt(2/fan_in);

Entradas_co1 = He(numero_entradas, Neuronas_capa_oculta);
term_ind_co1 = zeros(1, Neuronas_capa_oculta);

Entradas_co2 = He(Neuronas_capa_oculta, Neuronas_capa_oculta2);
term_ind_co2 = zeros(1, Neuronas_capa_oculta2);

Entradas_co3 = He(Neuronas_capa_oculta2, Neuronas_capa_oculta3);
term_ind_co3 = zeros(1, Neuronas_capa_oculta3);

entradas_cs  = He(Neuronas_capa_oculta3, numero_salidas);
term_salida  = zeros(1, numero_salidas);

datos_salida = zeros(1, numero_datos);

% Cálculo inicial de la salida de la red
for h = 1:numero_datos
    Calculo_salida_co1 = datos_entrada(h,:) * Entradas_co1 + term_ind_co1;
    Salidas_co1 = (Calculo_salida_co1 > 0) .* Calculo_salida_co1; % ReLU

    Calculo_salida_co2 = Salidas_co1 * Entradas_co2 + term_ind_co2;
    Salidas_co2 = (Calculo_salida_co2 > 0) .* Calculo_salida_co2; % ReLU

    Calculo_salida_co3 = Salidas_co2 * Entradas_co3 + term_ind_co3;
    Salidas_co3 = (Calculo_salida_co3 > 0) .* Calculo_salida_co3; % ReLU

    Calculo_salida = Salidas_co3 * entradas_cs + term_salida;
    datos_salida(h) = (Calculo_salida > 0) .* Calculo_salida;     % ReLU salida
end

aux  = datos_salida - datos_pm_train';  % ojo: columna
aux2 = aux .^ 2;
error_rmse = sqrt(1/numel(datos_pm_train) * sum(aux2));

%% PARÁMETROS DEL ALGORITMO ALEATORIO
salto = 5e-3;
dis = 0; 

niter = 1;
niter_aux = 1; 
disp(['Iteración ', num2str(niter), ': RMSE: ', num2str(error_rmse)])
cambio = 1e4; 
preciso = 1.05; 
umbral = 1e-15; 
otravez = 1;   

% Early Stopping
mejor_error_val = Inf;
contador_early  = 0;
paciencia       = 100000;

%% INICIALIZACIÓN DE PARÁMETROS ADAM
alpha = 0.00005; beta1 = 0.9; beta2 = 0.999; epsilon = 1e-8;
t_adam = 0;

m_co1 = zeros(size(Entradas_co1)); v_co1 = zeros(size(Entradas_co1));
m_b1  = zeros(size(term_ind_co1)); v_b1  = zeros(size(term_ind_co1));
m_co2 = zeros(size(Entradas_co2)); v_co2 = zeros(size(Entradas_co2));
m_b2  = zeros(size(term_ind_co2)); v_b2  = zeros(size(term_ind_co2));
m_co3 = zeros(size(Entradas_co3)); v_co3 = zeros(size(Entradas_co3));
m_b3  = zeros(size(term_ind_co3)); v_b3  = zeros(size(term_ind_co3));
m_cs  = zeros(size(entradas_cs));  v_cs  = zeros(size(entradas_cs));
m_bs  = zeros(size(term_salida));  v_bs  = zeros(size(term_salida));

%% PARÁMETROS DE CONTROL
error_rmse = sqrt(1/numel(datos_pm_train) * sum(aux2)) * 100;
niter = 1; iter_max = 1e6;
error_minimo = 0.3;

% Guarda pesos iniciales como "mejor" por si acaso no mejora nunca
pesos_mejor = {Entradas_co1, term_ind_co1, Entradas_co2, term_ind_co2, ...
               Entradas_co3, term_ind_co3, entradas_cs, term_salida};

%% ================= BUCLE DE ENTRENAMIENTO CON ADAM ============
% --- Ventana de control para parar con la tecla F ---
hctrl = figure('Name','Control entrenamiento (pulsa F para parar)');
set(hctrl, 'UserData', 0);                     % flag = 0 (seguir)
set(hctrl, 'KeyPressFcn', @keyHandlerF);       % callback de teclado

while error_rmse > error_minimo && niter < iter_max
    niter  = niter + 1;
    t_adam = t_adam + 1;

    % FORWARD TRAIN
    Z1 = datos_entrada * Entradas_co1 + repmat(term_ind_co1, numero_datos, 1);
    A1 = max(0, Z1);  % ReLU

    Z2 = A1 * Entradas_co2 + repmat(term_ind_co2, numero_datos, 1);
    A2 = max(0, Z2);  % ReLU

    Z3 = A2 * Entradas_co3 + repmat(term_ind_co3, numero_datos, 1);
    A3 = max(0, Z3);  % ReLU

    Z4 = A3 * entradas_cs + repmat(term_salida, numero_datos, 1);
    datos_salida_red = max(0, Z4);  % ReLU salida

    % BACKPROP
    E  = datos_salida_red - datos_pm_train;
    dZ4 = E .* (Z4 > 0);
    dW4 = A3' * dZ4;
    db4 = sum(dZ4, 1);

    dA3 = dZ4 * entradas_cs';
    dZ3 = dA3 .* (Z3 > 0);
    dW3 = A2' * dZ3;
    db3 = sum(dZ3, 1);

    dA2 = dZ3 * Entradas_co3';
    dZ2 = dA2 .* (Z2 > 0);
    dW2 = A1' * dZ2;
    db2 = sum(dZ2, 1);

    dA1 = dZ2 * Entradas_co2';
    dZ1 = dA1 .* (Z1 > 0);
    dW1 = datos_entrada' * dZ1;
    db1 = sum(dZ1, 1);

    % L2 regularización en pesos
    lambda = 1e-4;
    dW1 = dW1 + lambda * Entradas_co1;
    dW2 = dW2 + lambda * Entradas_co2;
    dW3 = dW3 + lambda * Entradas_co3;
    dW4 = dW4 + lambda * entradas_cs;

    % Gradient clipping
    clip = @(G,thr) max(min(G,thr), -thr);
    thr = 1.0;
    [dW1, dW2, dW3, dW4, db1, db2, db3, db4] = ...
        deal(clip(dW1,thr), clip(dW2,thr), clip(dW3,thr), clip(dW4,thr), ...
             clip(db1,thr), clip(db2,thr), clip(db3,thr), clip(db4,thr));

    % ACTUALIZACIONES CON ADAM
    [Entradas_co1, m_co1, v_co1] = adam_update(Entradas_co1, dW1, m_co1, v_co1, t_adam, alpha, beta1, beta2, epsilon);
    [term_ind_co1, m_b1, v_b1]   = adam_update(term_ind_co1, db1, m_b1, v_b1, t_adam, alpha, beta1, beta2, epsilon);

    [Entradas_co2, m_co2, v_co2] = adam_update(Entradas_co2, dW2, m_co2, v_co2, t_adam, alpha, beta1, beta2, epsilon);
    [term_ind_co2, m_b2, v_b2]   = adam_update(term_ind_co2, db2, m_b2, v_b2, t_adam, alpha, beta1, beta2, epsilon);

    [Entradas_co3, m_co3, v_co3] = adam_update(Entradas_co3, dW3, m_co3, v_co3, t_adam, alpha, beta1, beta2, epsilon);
    [term_ind_co3, m_b3, v_b3]   = adam_update(term_ind_co3, db3, m_b3, v_b3, t_adam, alpha, beta1, beta2, epsilon);

    [entradas_cs, m_cs, v_cs]    = adam_update(entradas_cs, dW4, m_cs, v_cs, t_adam, alpha, beta1, beta2, epsilon);
    [term_salida, m_bs, v_bs]    = adam_update(term_salida, db4, m_bs, v_bs, t_adam, alpha, beta1, beta2, epsilon);

    % ----- ERROR EN VALIDACIÓN -----
    Z1_val = datos_entrada_val * Entradas_co1 + repmat(term_ind_co1, size(datos_entrada_val,1), 1);
    A1_val = max(0, Z1_val);

    Z2_val = A1_val * Entradas_co2 + repmat(term_ind_co2, size(datos_entrada_val,1), 1);
    A2_val = max(0, Z2_val);

    Z3_val = A2_val * Entradas_co3 + repmat(term_ind_co3, size(datos_entrada_val,1), 1);
    A3_val = max(0, Z3_val);

    Z4_val = A3_val * entradas_cs + repmat(term_salida, size(datos_entrada_val,1), 1);
    datos_salida_val_red = max(0, Z4_val);

    datos_salida_val = datos_pm_valid(:);
    err_val      = datos_salida_val_red(:) - datos_salida_val;
    err_val_rmse = sqrt(mean(err_val .^ 2));

    if err_val_rmse < mejor_error_val
        mejor_error_val = err_val_rmse;
        contador_early  = 0;
        pesos_mejor = {Entradas_co1, term_ind_co1, Entradas_co2, term_ind_co2, ...
                       Entradas_co3, term_ind_co3, entradas_cs, term_salida};
    else
        contador_early = contador_early + 1;
    end

    if contador_early >= paciencia
        disp(['Early stopping activado en iteración ', num2str(niter), ...
              '. Mejor RMSE validación: ', num2str(mejor_error_val)]);
        break;
    end

    % ----- RMSE TRAIN -----
    aux  = datos_salida_red(:) - datos_pm_train(:);
    aux2 = aux .^ 2;
    error_rmse = sqrt(mean(aux2));

    if mod(niter, 100) == 0
        fprintf("Iteración %d: RMSE_train = %.4f\n", niter, error_rmse);
    end
    % ==========================================================
    %  PERMITIR QUE MATLAB PROCSESE LA VENTANA Y LAS TECLAS
    % ==========================================================
    drawnow;  % IMPORTANTE: sin esto no se procesan eventos de teclado

    % Si cierras la ventana -> paramos el entrenamiento (pero seguimos script)
    if ~ishandle(hctrl)
        disp('Ventana de control cerrada. Parando entrenamiento...');
        break;   % solo sale del WHILE, NO del script
    end

    % Si se ha pulsado F -> paramos el entrenamiento (pero seguimos script)
    if get(hctrl, 'UserData') == 1
        disp('Tecla F pulsada. Parando entrenamiento y usando pesos actuales...');
        break;   % solo sale del WHILE, NO del script
    end
end   % <-- fin del while


%% ========= RESTAURAR MEJORES PESOS Y MÉTRICAS TRAIN ===========
Entradas_co1 = pesos_mejor{1}; term_ind_co1 = pesos_mejor{2};
Entradas_co2 = pesos_mejor{3}; term_ind_co2 = pesos_mejor{4};
Entradas_co3 = pesos_mejor{5}; term_ind_co3 = pesos_mejor{6};
entradas_cs  = pesos_mejor{7}; term_salida  = pesos_mejor{8};

% Forward final train
Z1 = datos_entrada * Entradas_co1 + repmat(term_ind_co1, numero_datos, 1);
A1 = max(0, Z1);
Z2 = A1 * Entradas_co2 + repmat(term_ind_co2, numero_datos, 1);
A2 = max(0, Z2);
Z3 = A2 * Entradas_co3 + repmat(term_ind_co3, numero_datos, 1);
A3 = max(0, Z3);
Z4 = A3 * entradas_cs + repmat(term_salida, numero_datos, 1);
datos_salida_red = max(0, Z4);

s_real = datos_pm_train(:);
s_pred = datos_salida_red(:);

aux  = s_pred - s_real;
aux2 = aux .^ 2;
error_rmse = sqrt(mean(aux2));
error_max_abs = max(abs(aux));

media_pred = mean(s_pred);
media_real = mean(s_real);
var_pred = sum((s_pred - media_pred).^2);
var_real = sum((s_real - media_real).^2);
num_R = sum((s_pred - media_pred) .* (s_real - media_real));
den_R = sqrt(var_pred * var_real);
R = num_R / den_R;
R2 = R^2;

Rp2_train = 1 - sum(abs(s_real - s_pred).^2) / sum(abs(s_real - media_pred).^2);

std_pred = std(s_pred);
std_real = std(s_real);
NSD = std_pred / std_real;
Enp = sqrt(1 + NSD^2 - 2 * NSD * R);

error_relativo_diario = abs(s_pred - s_real);
dias_bien_predichos = sum(error_relativo_diario < 1);
porcentaje_bien_predichos = dias_bien_predichos / length(s_real) * 100;

fprintf('\n--- MÉTRICAS FINALES ENTRENAMIENTO ---\n');
fprintf('RMSE_train: %.2f\n', error_rmse);
fprintf('Error máximo absoluto: %.4f\n', error_max_abs);
fprintf('R2: %.4f\n', R2);
fprintf('R''²: %.4f\n', Rp2_train);
fprintf('NSD: %.4f\n', NSD);
fprintf('En’ (EN): %.4f\n', Enp);
fprintf('Intervalos bien predichos (error < 1): %d de %d (%.2f%%)\n', ...
    dias_bien_predichos, length(s_real), porcentaje_bien_predichos);

%% ======================== FASE DE TEST ========================
numero_datos_test = size(datos_entrada_test, 1);

Z1_test = datos_entrada_test * Entradas_co1 + repmat(term_ind_co1, numero_datos_test, 1);
A1_test = max(0, Z1_test);
Z2_test = A1_test * Entradas_co2 + repmat(term_ind_co2, numero_datos_test, 1);
A2_test = max(0, Z2_test);
Z3_test = A2_test * Entradas_co3 + repmat(term_ind_co3, numero_datos_test, 1);
A3_test = max(0, Z3_test);
Z4_test = A3_test * entradas_cs + repmat(term_salida, numero_datos_test, 1);
salida_test = max(0, Z4_test);

datos_rad_test_Ho = datos_pm_test(:);
salida_test_Ho    = salida_test(:);

error_test       = salida_test_Ho - datos_rad_test_Ho;
error_test_cuad  = error_test .^ 2;
RMSE_test        = sqrt(mean(error_test_cuad));
error_max_abs_test = max(abs(error_test));

media_pred_test = mean(salida_test_Ho);
media_real_test = mean(datos_rad_test_Ho);
num_R_test = sum((salida_test_Ho - media_pred_test) .* (datos_rad_test_Ho - media_real_test));
den_R_test = sqrt(sum((salida_test_Ho - media_pred_test).^2) * sum((datos_rad_test_Ho - media_real_test).^2));
R_test  = num_R_test / den_R_test;
R2_test = R_test^2;

Rp2_test = 1 - sum(abs(salida_test_Ho - datos_rad_test_Ho).^2) / sum(abs(datos_rad_test_Ho - media_pred_test).^2);

std_pred_test = std(salida_test_Ho);
std_real_test = std(datos_rad_test_Ho);
NSD_test = std_pred_test / std_real_test;
Enp_test = sqrt(1 + NSD_test^2 - 2 * NSD_test * R_test);

error_relativo_diario_test = abs(salida_test_Ho - datos_rad_test_Ho);
dias_bien_predichos_test = sum(error_relativo_diario_test < 1);
porcentaje_bien_predichos_test = dias_bien_predichos_test / length(datos_rad_test_Ho) * 100;

fprintf('\n--- RESULTADOS DE TEST ---\n');
fprintf('RMSE_test: %.2f\n', RMSE_test);
fprintf('Error máximo absoluto: %.4f\n', error_max_abs_test);
fprintf('R2: %.4f\n', R2_test);
fprintf('R''²: %.4f\n', Rp2_test);
fprintf('NSD: %.4f\n', NSD_test);
fprintf('En’ (EN): %.4f\n', Enp_test);
fprintf('intervalos bien predichos (error < 1): %d de %d (%.2f%%)\n', ...
    dias_bien_predichos_test, length(datos_rad_test_Ho), porcentaje_bien_predichos_test);

%% =================== GRÁFICOS =========================
figure;
plot(s_pred, 'r', 'LineWidth', 2)
hold on
plot(s_real, 'b', 'LineWidth', 2)
legend('Predicción', 'Datos medidos')
title('Predicción de PM con red neuronal (Entrenamiento)');
xlabel('Índice de muestra'); ylabel(POLLUTANT);
grid on

figure;
plot(datos_salida_val_red, 'r', 'LineWidth', 2)
hold on
plot(datos_pm_valid, 'b', 'LineWidth', 2)
legend('Predicción', 'Datos medidos')
title('Predicción de PM con red neuronal (Validación)');
xlabel('Índice de muestra'); ylabel(POLLUTANT);
grid on

figure;
plot(1:numero_datos_test, datos_pm_test, 'b', 'LineWidth', 1.5); hold on;
plot(1:numero_datos_test, salida_test, 'r--', 'LineWidth', 1.5);
legend('Medido', 'Estimado');
xlabel('Índice de muestra');
ylabel(POLLUTANT);
title('Resultados de la Fase de Test');
grid on

%% ========== FUNCIONES LOCALES AL FINAL DEL SCRIPT =============

function [v_norm, settings, v] = leer_y_normalizar(file, sheet, col, fila_ini, fila_fin)
    % Lee una columna de un Excel con posibles comas decimales,
    % la convierte a número, la devuelve como vector fila y la normaliza [0,1].

    range = sprintf('%s%d:%s%d', col, fila_ini, col, fila_fin);
    raw   = readcell(file, 'Sheet', sheet, 'Range', range);

    S = string(raw);
    S = replace(S, ',', '.');      % por si hay comas
    v = str2double(S)';            % vector fila

    [v_norm, settings] = mapminmax(v, 0, 1);
end
function keyHandlerF(src, event)
    % Si se pulsa F (o f) en la ventana, marcamos el flag en UserData
    if strcmpi(event.Key, 'f')
        set(src, 'UserData', 1);
        disp('>> F pulsada: se solicitará parada al final de esta iteración.');
    end
end
function [W, m, v] = adam_update(W, grad, m, v, t, alpha, beta1, beta2, epsilon)
    m = beta1 * m + (1 - beta1) * grad;
    v = beta2 * v + (1 - beta2) * (grad.^2);
    m_hat = m / (1 - beta1^t);
    v_hat = v / (1 - beta2^t);
    W = W - alpha * m_hat ./ (sqrt(v_hat) + epsilon);
end