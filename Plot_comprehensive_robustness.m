%% Comprehensive RQA Parameter Robustness Analysis - Visualization
% MATLAB 绘图脚本
% 生成 6 子图：3个参数敏感性 + 3个Case对比
% 作者：Claude AI
% 日期：2026-01-28

clear; clc; close all;

%% 1. 加载数据
fprintf('Loading data from comprehensive_robustness_analysis.mat...\n');
load('comprehensive_robustness_analysis.mat');
fprintf('✓ Data loaded successfully!\n\n');

%% 2. 配置绘图参数
% 颜色方案
colors.Far = [31, 119, 180] / 255;   % 蓝色
colors.Mid = [255, 127, 14] / 255;   % 橙色
colors.Near = [214, 39, 40] / 255;   % 红色

% 图表尺寸 - 改为 2×2 布局
fig = figure('Position', [100, 100, 1400, 900]);
set(fig, 'Color', 'w');

%% 3. 子图布局（2行2列）
% 第一行：ε, η 敏感性
% 第二行：d 敏感性, Case 对比

%% ==================== 第一行 ====================

%% 子图 (a): ε (Recurrence Threshold) 敏感性
subplot(2, 2, 1);
hold on; grid on; box on;

% 绘制三条曲线 + 置信区间
scenarios = {'Far', 'Mid', 'Near'};
for i = 1:length(scenarios)
    scenario = scenarios{i};
    
    % 提取数据
    mean_data = eval(['case4_eps_' scenario '_mean']);
    lower_data = eval(['case4_eps_' scenario '_lower']);
    upper_data = eval(['case4_eps_' scenario '_upper']);
    
    % 过滤 NaN
    valid_idx = ~isnan(mean_data);
    x = epsilon_quantiles(valid_idx);
    y_mean = mean_data(valid_idx);
    y_lower = lower_data(valid_idx);
    y_upper = upper_data(valid_idx);
    
    % 绘制置信区间（阴影）
    fill([x, fliplr(x)], [y_upper, fliplr(y_lower)], ...
         colors.(scenario), 'FaceAlpha', 0.2, 'EdgeColor', 'none');
    
    % 绘制均值线
    plot(x, y_mean, 'o-', 'Color', colors.(scenario), ...
         'LineWidth', 2.5, 'MarkerSize', 7, 'MarkerFaceColor', colors.(scenario), ...
         'DisplayName', ['Bus Pair: ' scenario]);
end

xlabel('Recurrence Threshold $\epsilon$ (Percentile %)', 'Interpreter', 'latex', 'FontSize', 13, 'FontWeight', 'bold');
ylabel('Coordination Gain $\Gamma_\eta$', 'Interpreter', 'latex', 'FontSize', 13, 'FontWeight', 'bold');
title('(a) Sensitivity to $\epsilon$ ($\eta=10$ ms, $d=3$)', 'Interpreter', 'latex', 'FontSize', 14, 'FontWeight', 'bold');
legend('Location', 'best', 'FontSize', 11, 'Interpreter', 'latex');
set(gca, 'FontSize', 11, 'LineWidth', 1.2);
xlim([4, 26]);

%% 子图 (b): η (Time Lag) 敏感性
subplot(2, 2, 2);
hold on; grid on; box on;

for i = 1:length(scenarios)
    scenario = scenarios{i};
    
    mean_data = eval(['case4_eta_' scenario '_mean']);
    lower_data = eval(['case4_eta_' scenario '_lower']);
    upper_data = eval(['case4_eta_' scenario '_upper']);
    
    valid_idx = ~isnan(mean_data);
    x = eta_range(valid_idx);
    y_mean = mean_data(valid_idx);
    y_lower = lower_data(valid_idx);
    y_upper = upper_data(valid_idx);
    
    fill([x, fliplr(x)], [y_upper, fliplr(y_lower)], ...
         colors.(scenario), 'FaceAlpha', 0.2, 'EdgeColor', 'none');
    
    plot(x, y_mean, 's-', 'Color', colors.(scenario), ...
         'LineWidth', 2.5, 'MarkerSize', 7, 'MarkerFaceColor', colors.(scenario), ...
         'DisplayName', ['Bus Pair: ' scenario]);
end

xlabel('Time Lag $\eta$ (ms)', 'Interpreter', 'latex', 'FontSize', 13, 'FontWeight', 'bold');
ylabel('Coordination Gain $\Gamma_\eta$', 'Interpreter', 'latex', 'FontSize', 13, 'FontWeight', 'bold');
title('(b) Sensitivity to $\eta$ ($\epsilon=10\%$, $d=3$)', 'Interpreter', 'latex', 'FontSize', 14, 'FontWeight', 'bold');
legend('Location', 'best', 'FontSize', 11, 'Interpreter', 'latex');
set(gca, 'FontSize', 11, 'LineWidth', 1.2);

%% ==================== 第二行 ====================

%% 子图 (c): d (Embedding Dimension) 敏感性 - Case 4
subplot(2, 2, 3);
hold on; grid on; box on;

for i = 1:length(scenarios)
    scenario = scenarios{i};
    
    mean_data = eval(['case4_d_' scenario '_mean']);
    lower_data = eval(['case4_d_' scenario '_lower']);
    upper_data = eval(['case4_d_' scenario '_upper']);
    
    valid_idx = ~isnan(mean_data);
    x = d_range(valid_idx);
    y_mean = mean_data(valid_idx);
    y_lower = lower_data(valid_idx);
    y_upper = upper_data(valid_idx);
    
    fill([x, fliplr(x)], [y_upper, fliplr(y_lower)], ...
         colors.(scenario), 'FaceAlpha', 0.2, 'EdgeColor', 'none');
    
    plot(x, y_mean, '^-', 'Color', colors.(scenario), ...
         'LineWidth', 2.5, 'MarkerSize', 8, 'MarkerFaceColor', colors.(scenario), ...
         'DisplayName', ['Bus Pair: ' scenario]);
end

xlabel('Embedding Dimension $d$', 'Interpreter', 'latex', 'FontSize', 13, 'FontWeight', 'bold');
ylabel('Laminarity (LAM)', 'Interpreter', 'latex', 'FontSize', 13, 'FontWeight', 'bold');
title('(c) Sensitivity to $d$ (Case 4, LAM metric)', 'Interpreter', 'latex', 'FontSize', 14, 'FontWeight', 'bold');
legend('Location', 'best', 'FontSize', 11, 'Interpreter', 'latex');
set(gca, 'FontSize', 11, 'LineWidth', 1.2, 'XTick', d_range);
ylim([0.5, 1.0]);

%% 子图 (f): 空间梯度对比柱状图
subplot(2, 2, 4);
hold on; grid on; box on;

% 计算平均 LAM (跨所有 d)
lam_case1 = zeros(1, 3);
lam_case4 = zeros(1, 3);
err_case1 = zeros(1, 3);
err_case4 = zeros(1, 3);

for i = 1:length(scenarios)
    scenario = scenarios{i};
    
    % Case 1
    data1 = eval(['case1_d_' scenario '_mean']);
    valid1 = data1(~isnan(data1));
    lam_case1(i) = mean(valid1);
    err_case1(i) = std(valid1);
    
    % Case 4
    data4 = eval(['case4_d_' scenario '_mean']);
    valid4 = data4(~isnan(data4));
    lam_case4(i) = mean(valid4);
    err_case4(i) = std(valid4);
end

x_pos = 1:3;
width = 0.35;

% 绘制柱状图
b1 = bar(x_pos - width/2, lam_case1, width, 'FaceColor', [0.18, 0.55, 0.34], ...
         'FaceAlpha', 0.8, 'DisplayName', 'Case 1 (Normal PLL)');
b2 = bar(x_pos + width/2, lam_case4, width, 'FaceColor', [0.84, 0.15, 0.16], ...
         'FaceAlpha', 0.8, 'DisplayName', 'Case 4 (Low PLL)');

% 添加误差棒
errorbar(x_pos - width/2, lam_case1, err_case1, 'k.', 'LineWidth', 1.5, 'CapSize', 10);
errorbar(x_pos + width/2, lam_case4, err_case4, 'k.', 'LineWidth', 1.5, 'CapSize', 10);

% 添加数值标签
for i = 1:3
    text(x_pos(i) - width/2, lam_case1(i) + 0.02, sprintf('%.3f', lam_case1(i)), ...
         'HorizontalAlignment', 'center', 'FontSize', 9, 'FontWeight', 'bold');
    text(x_pos(i) + width/2, lam_case4(i) + 0.02, sprintf('%.3f', lam_case4(i)), ...
         'HorizontalAlignment', 'center', 'FontSize', 9, 'FontWeight', 'bold');
end

xlabel('Bus Pair', 'Interpreter', 'latex', 'FontSize', 13, 'FontWeight', 'bold');
ylabel('Mean LAM (across $d$)', 'Interpreter', 'latex', 'FontSize', 13, 'FontWeight', 'bold');
title('(f) Spatial Gradient Comparison', 'Interpreter', 'latex', 'FontSize', 14, 'FontWeight', 'bold');
set(gca, 'XTick', x_pos, 'XTickLabel', scenarios, 'FontSize', 12);
legend('Location', 'northwest', 'FontSize', 11, 'Interpreter', 'latex');
ylim([0.5, 1.0]);
set(gca, 'FontSize', 11, 'LineWidth', 1.2);

%% 4. 添加总标题
sgtitle('RQA Parameter Robustness Analysis', ...
        'FontSize', 16, 'FontWeight', 'bold', 'Interpreter', 'latex');

%% 5. 保存图片
fprintf('\nSaving figures...\n');

% 保存为 PNG (高分辨率)
print(fig, 'comprehensive_robustness_analysis.png', '-dpng', '-r300');
fprintf('✓ Saved: comprehensive_robustness_analysis.png\n');

% 保存为 EPS (矢量图，用于 LaTeX)
print(fig, 'comprehensive_robustness_analysis.eps', '-depsc');
fprintf('✓ Saved: comprehensive_robustness_analysis.eps\n');

% 保存为 PDF
print(fig, 'comprehensive_robustness_analysis.pdf', '-dpdf', '-r300');
fprintf('✓ Saved: comprehensive_robustness_analysis.pdf\n');

% 保存为 FIG (可编辑)
savefig(fig, 'comprehensive_robustness_analysis.fig');
fprintf('✓ Saved: comprehensive_robustness_analysis.fig\n');

fprintf('\n✓✓✓ Visualization completed successfully! ✓✓✓\n');

%% 6. 打印统计摘要
fprintf('\n=======================================================\n');
fprintf('STATISTICAL SUMMARY\n');
fprintf('=======================================================\n');

fprintf('\n--- Case 1 vs Case 4: Mean LAM Comparison ---\n');
fprintf('%-8s %-12s %-12s %-12s\n', 'Scenario', 'Case 1', 'Case 4', 'Difference');
fprintf('---------------------------------------------------\n');
for i = 1:3
    fprintf('%-8s %.4f       %.4f       %+.4f\n', ...
            scenarios{i}, lam_case1(i), lam_case4(i), lam_case1(i) - lam_case4(i));
end

fprintf('\n--- Spatial Gradient (Near - Far) ---\n');
gradient_case1 = lam_case1(3) - lam_case1(1);
gradient_case4 = lam_case4(3) - lam_case4(1);
fprintf('Case 1 (Normal PLL): ΔLAM = %+.4f\n', gradient_case1);
fprintf('Case 4 (Low PLL):    ΔLAM = %+.4f\n', gradient_case4);
fprintf('Gradient change:     %.1f%%\n', (gradient_case4 - gradient_case1) / abs(gradient_case1) * 100);

fprintf('\n=======================================================\n');