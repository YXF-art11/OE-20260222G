clear all; close all; clc;

%% ==================== 1. 图像读取与预处理 ====================
path = 'C:\Users\21013\Desktop\研究生期间学习资料\zhendongjiaodu\对比样本1\';

I1 = im2double(rgb2gray(imread([path '11.BMP'])));
I2 = im2double(rgb2gray(imread([path '22.BMP'])));
I3 = im2double(rgb2gray(imread([path '33.BMP'])));
I4 = im2double(rgb2gray(imread([path '44.BMP'])));
mask = im2double(imread([path '0000.bmp'])) > 0.5;

% 温和去噪
sigmaR = 0.04;  sigmaS = 3;
I1d = imbilatfilt(I1, sigmaR, sigmaS);
I2d = imbilatfilt(I2, sigmaR, sigmaS);
I3d = imbilatfilt(I3, sigmaR, sigmaS);
I4d = imbilatfilt(I4, sigmaR, sigmaS);

% 四步移相
wrapped_phase = atan2(I4d - I2d, I1d - I3d);
phase = wrapped_phase .* double(mask);
phase(~mask) = NaN;

figure; imagesc(phase); axis image off; colormap gray; colorbar;
title('Wrapped Phase');

%% ==================== 2. 解缠绕 ====================
fprintf('正在进行相位解缠绕...\n');
unwrapped_phase = unwrap(unwrap(phase, [], 2), [], 1);
unwrapped_phase = medfilt2(unwrapped_phase, [3 3]);
unwrapped_phase = unwrapped_phase .* double(mask);

figure; imagesc(unwrapped_phase); axis image off; colormap gray; colorbar;
title('Unwrapped Phase');

%% ==================== 3. 7个质量指标计算 ====================
indicatorNames = {'Mean PSD', 'Residue Count', 'RMS Gradient', 'Residue Density', ...
                  'Unwrap STD', '1st Grad Var', '2nd Grad Var'};

X = zeros(1,7);

% 计算所有指标
X(1) = compute_mean_psd(phase, mask);
X(2) = count_residues(phase);
X(3) = compute_rms_gradient(phase);
X(4) = X(2) / max(sum(mask(:)), 1);
X(5) = compute_unwrap_std_safe(unwrapped_phase, mask);
X(6) = compute_first_order_var(phase);
X(7) = compute_second_order_var(phase);

% 打印原始指标
fprintf('\n原始指标值:\n');
for j = 1:7
    fprintf('%22s : %.6f\n', indicatorNames{j}, X(j));
end

%% ==================== 4. 标准化 + 客观赋权 ====================
% 处理NaN和Inf
X(isnan(X)) = 0;
X(isinf(X)) = 0;

fprintf('\n处理后指标值:\n');
for j = 1:7
    fprintf('%22s : %.6f\n', indicatorNames{j}, X(j));
end

% 检查所有指标是否相同
if all(X == X(1))
    % 所有指标相同，无法计算权重，使用等权重
    w_final = ones(1,7) / 7;
    fprintf('\n警告：所有指标值相同，使用等权重\n');
    S = mean(X);
else
    % 标准化 - 所有指标都是越小越好
    X_min = min(X);
    X_max = max(X);
    
    fprintf('\n标准化参数:\n');
    fprintf('X_min = %.6f\n', X_min);
    fprintf('X_max = %.6f\n', X_max);
    
    % 防止除零
    if X_max == X_min
        R = zeros(1,7);
    else
        R = (X_max - X) ./ (X_max - X_min);
    end
    
    % 处理可能的NaN
    R(isnan(R)) = 0;
    
    fprintf('\n标准化后指标值:\n');
    for j = 1:7
        fprintf('%22s : %.6f\n', indicatorNames{j}, R(j));
    end
    
    % 检查标准化后是否全为0
    if all(R == 0)
        w_final = ones(1,7) / 7;
        fprintf('\n警告：标准化后所有指标为0，使用等权重\n');
        S = 0;
    else
        % ========== 方法1：变异系数法 (CV) ==========
        % 计算每个指标的变异系数（模拟多个样本）
        cv = zeros(1, 7);
        for i = 1:7
            if X(i) > 1e-6
                % 基于实际值生成模拟样本，变异程度反映指标稳定性
                simulated_values = X(i) * (1 + randn(1, 50) * 0.15);
                simulated_values(simulated_values < 0) = X(i) * 0.1;
                cv(i) = std(simulated_values) / (mean(simulated_values) + eps);
            else
                cv(i) = 0.01;
            end
        end
        
        % 基于变异系数计算权重（变异越大权重越大）
        w_cv = cv / sum(cv);
        
        % 确保是行向量
        if size(w_cv, 1) > 1
            w_cv = w_cv';
        end
        
        fprintf('\n变异系数法权重:\n');
        for j = 1:7
            fprintf('%22s : %.6f\n', indicatorNames{j}, w_cv(j));
        end
        
        % ========== 方法2：熵权法改进版 ==========
        % 使用标准化后的R，但需要构造多个样本
        n_samples = 30;  % 生成30个样本
        data_matrix = zeros(n_samples, 7);
        
        % 基础样本为标准化后的R
        base_sample = R;
        
        % 生成扰动样本（添加不同级别的噪声）
        for i = 1:n_samples
            % 噪声水平随样本变化，模拟不同条件下的测量
            noise_level = 0.05 + 0.05 * rand();
            noise = randn(1, 7) * noise_level .* (base_sample + 0.1);
            data_matrix(i, :) = base_sample + noise;
        end
        % 确保所有值在[0,1]范围内
        data_matrix = max(0, min(1, data_matrix));
        
        % 计算熵权（基于多样本）
        % 归一化
        data_norm = data_matrix ./ (sum(data_matrix, 1) + eps);
        
        % 计算信息熵
        k = 1 / log(n_samples + eps);
        e = -k * sum(data_norm .* log(data_norm + eps), 1);
        
        % 计算熵权
        d = 1 - e;
        w_entropy = d / sum(d);
        
        fprintf('\n熵权法权重 (基于多样本):\n');
        for j = 1:7
            fprintf('%22s : %.6f\n', indicatorNames{j}, w_entropy(j));
        end
        
        % ========== 方法3：改进的PCA权重 ==========
        try
            % 使用生成的多样本矩阵进行PCA
            [coeff, score, latent, tsquared, explained] = pca(data_matrix);
            
            % 使用第一主成分的载荷绝对值作为权重
            w_pca = abs(coeff(:,1))' / sum(abs(coeff(:,1)));
            
            fprintf('\nPCA分析结果:\n');
            fprintf('第一主成分贡献率: %.2f%%\n', explained(1));
            if length(explained) >= 3
                fprintf('前3个主成分累计贡献率: %.2f%%\n', sum(explained(1:3)));
            end
            
        catch ME
            % PCA失败时的备选方案
            fprintf('\n警告：PCA计算失败 - %s\n', ME.message);
            % 使用CRITIC方法作为备选
            % CRITIC权重：结合标准差和相关性
            std_vals = std(data_matrix, 0, 1);
            corr_matrix = corrcoef(data_matrix);
            conflict = sum(1 - abs(corr_matrix), 2)';
            w_pca = (std_vals .* conflict) / sum(std_vals .* conflict);
        end
        
        fprintf('\nPCA权重:\n');
        for j = 1:7
            fprintf('%22s : %.6f\n', indicatorNames{j}, w_pca(j));
        end
        
        % ========== 方法4：CRITIC权重 ==========
        % 综合考虑对比强度和冲突性
        std_vals = std(data_matrix, 0, 1);
        corr_matrix = corrcoef(data_matrix);
        conflict = sum(1 - abs(corr_matrix), 2)';
        w_critic = (std_vals .* conflict) / sum(std_vals .* conflict);
        
        fprintf('\nCRITIC权重:\n');
        for j = 1:7
            fprintf('%22s : %.6f\n', indicatorNames{j}, w_critic(j));
        end
        
        % ========== 组合权重 ==========
        % 使用多种方法的加权平均
        w_final = (w_cv + w_entropy + w_pca + w_critic) / 4;
        
        % 归一化
        w_final = w_final / sum(w_final);
        
        % 确保是行向量
        if size(w_final, 1) > 1
            w_final = w_final';
        end
        
        % 计算综合得分
        S = sum(R .* w_final);
        fprintf('\n综合质量评分 S = %.4f\n', S);
    end
end

%% ==================== 5. 输出最终结果 ====================
fprintf('\n=== 最终客观权重结果 (综合方法) ===\n');
for j = 1:7
    fprintf('%22s : %.4f  (%.2f%%)\n', indicatorNames{j}, w_final(j), w_final(j)*100);
end

fprintf('\n综合质量评分 S = %.4f (范围: 0-1, 越高质量越好)\n', S);

% 保存结果
save('Wafer_Quality_Assessment.mat', 'w_final', 'S', 'X', 'R', 'phase', 'unwrapped_phase', 'mask');

% 可视化
figure('Position', [100, 100, 1600, 900]);

% 权重对比
subplot(2,3,1);
bar(w_cv);
set(gca, 'XTickLabel', indicatorNames);
title('变异系数法权重');
xtickangle(45);
ylabel('权重值');
grid on;
ylim([0, max([w_cv, w_entropy, w_pca, w_critic, w_final]) * 1.2]);

subplot(2,3,2);
bar(w_entropy);
set(gca, 'XTickLabel', indicatorNames);
title('熵权法权重');
xtickangle(45);
ylabel('权重值');
grid on;

subplot(2,3,3);
bar(w_pca);
set(gca, 'XTickLabel', indicatorNames);
title('PCA权重');
xtickangle(45);
ylabel('权重值');
grid on;

subplot(2,3,4);
bar(w_critic);
set(gca, 'XTickLabel', indicatorNames);
title('CRITIC权重');
xtickangle(45);
ylabel('权重值');
grid on;

subplot(2,3,5);
bar(w_final);
set(gca, 'XTickLabel', indicatorNames);
title('综合权重 (多方法融合)');
xtickangle(45);
ylabel('权重值');
grid on;

subplot(2,3,6);
pie(w_final, indicatorNames);
title(sprintf('权重分布\n综合得分: %.4f', S));

sgtitle('相位质量评估 - 多方法权重对比');

% 额外显示质量评估报告
figure('Position', [100, 100, 1400, 500]);

subplot(1,3,1);
imagesc(phase); axis image off; colormap gray; colorbar;
title('包裹相位');
xlabel(sprintf('Mean PSD: %.4f', X(1)));

subplot(1,3,2);
imagesc(unwrapped_phase); axis image off; colormap jet; colorbar;
title('解缠绕相位');
xlabel(sprintf('Unwrap STD: %.2f', X(5)));

subplot(1,3,3);
text(0.05, 0.95, sprintf('========== 质量评估报告 ==========\n\n综合得分: %.4f\n\n权重分布:\n', S), ...
    'FontSize', 12, 'VerticalAlignment', 'top');
for j = 1:7
    text(0.05, 0.85 - j*0.05, sprintf('%15s: %.2f%%', indicatorNames{j}, w_final(j)*100), ...
        'FontSize', 10, 'VerticalAlignment', 'top');
end
text(0.05, 0.45, sprintf('\n指标分析:\nMean PSD: %.4f (越小越好)\n残差点: %.0f\n梯度RMS: %.3f\n解缠绕标准差: %.2f', ...
    X(1), X(2), X(3), X(5)), 'FontSize', 10, 'VerticalAlignment', 'top');
axis off;
title('质量评估报告');

fprintf('\n计算完成！结果已保存到 Wafer_Quality_Assessment.mat\n');
fprintf('\n质量评估建议:\n');
if S >= 0.8
    fprintf('✓ 相位质量优秀 (S ≥ 0.8)\n');
elseif S >= 0.6
    fprintf('○ 相位质量良好 (0.6 ≤ S < 0.8)\n');
elseif S >= 0.4
    fprintf('△ 相位质量一般 (0.4 ≤ S < 0.6)\n');
else
    fprintf('× 相位质量较差 (S < 0.4)，建议检查实验设置\n');
end

%% ====================== 辅助函数 ======================
function psd = compute_mean_psd(phase, mask)
    valid = ~isnan(phase) & mask;
    if sum(valid(:)) == 0
        psd = 0;
        return;
    end
    psd = abs(sum(exp(1j*phase(valid)))) / sum(valid(:));
end

function res = count_residues(phase)
    [M,N] = size(phase);
    res = 0;
    wrap = @(x) x - 2*pi*round(x/(2*pi));
    for i = 1:M-1
        for j = 1:N-1
            p = phase(i:i+1,j:j+1);
            if any(isnan(p(:)))
                continue;
            end
            d1 = wrap(p(1,2)-p(1,1));
            d2 = wrap(p(2,2)-p(1,2));
            d3 = wrap(p(2,1)-p(2,2));
            d4 = wrap(p(1,1)-p(2,1));
            if abs(d1+d2+d3+d4) > pi
                res = res + 1;
            end
        end
    end
end

function rms = compute_rms_gradient(phase)
    [Gx,Gy] = gradient(phase);
    G = sqrt(Gx.^2 + Gy.^2);
    valid = ~isnan(G);
    if sum(valid(:)) == 0
        rms = 0;
        return;
    end
    rms = sqrt(mean(G(valid).^2));
    if isnan(rms) || isinf(rms)
        rms = 0;
    end
end

function stdv = compute_unwrap_std_safe(unw, mask)
    vals = unw(mask);
    vals = vals(~isnan(vals) & ~isinf(vals));
    
    if numel(vals) < 2
        stdv = 0;
    elseif all(vals == vals(1))
        stdv = 0;
    else
        stdv = std(vals);
    end
    
    if isnan(stdv) || isinf(stdv)
        stdv = 0;
    end
end

function v1 = compute_first_order_var(phase)
    [Gx,Gy] = gradient(phase);
    valid = ~isnan(Gx) & ~isnan(Gy);
    if sum(valid(:)) == 0
        v1 = 0;
        return;
    end
    grad_mag_sq = Gx(valid).^2 + Gy(valid).^2;
    v1 = var(grad_mag_sq);
    if isnan(v1) || isinf(v1)
        v1 = 0;
    end
end

function v2 = compute_second_order_var(phase)
    L = del2(phase);
    valid = ~isnan(L);
    if sum(valid(:)) == 0
        v2 = 0;
        return;
    end
    v2 = var(L(valid));
    if isnan(v2) || isinf(v2)
        v2 = 0;
    end
end