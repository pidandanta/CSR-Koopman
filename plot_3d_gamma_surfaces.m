%% 3D Gamma折面图生成工具
% 展示：
%   X轴：时间延迟η（ms）
%   Y轴：GFM渗透率（%）
%   Z轴：协调增益Γ
%   不同节点对用不同颜色的曲面

clear; close all; clc;

%% 数据定义

% 时间延迟（ms）
ETA_MS = [10, 20, 50, 100, 200];

% GFM渗透率（%）
GFM_PERCENTS = [20, 40, 60, 80, 100];

% Γ数据（GFM% × η → Γ）
% 来自实际CFR分析结果
GAMMA_DATA.Node1_vs_Node11 = [  % 远距离节点
    1.0132, 1.0127, 1.0172, 1.0198, 1.0150;  % eta=10ms
    1.0270, 1.0303, 1.0384, 1.0410, 1.0360;  % eta=20ms
    1.0734, 1.1008, 1.1098, 1.1129, 1.1070;  % eta=50ms
    1.0733, 1.0964, 1.1390, 1.1726, 1.1785;  % eta=100ms
    1.0798, 1.1085, 1.1308, 1.1411, 1.1465   % eta=200ms
];

GAMMA_DATA.Node3_vs_Node11 = [  % 中距离节点
    1.0132, 1.0155, 1.0166, 1.0125, 1.0125;
    1.0270, 1.0366, 1.0376, 1.0275, 1.0258;
    1.0738, 1.1077, 1.1088, 1.0977, 1.0870;
    1.0733, 1.0963, 1.1295, 1.1651, 1.1746;
    1.0798, 1.1084, 1.1208, 1.1231, 1.1237
];

GAMMA_DATA.Node6_vs_Node11 = [  % 近距离节点
    1.0207, 1.0207, 1.0207, 1.0207, 1.0207;
    1.0407, 1.0407, 1.0404, 1.0404, 1.0401;
    1.0592, 1.0884, 1.0882, 1.0883, 1.0879;
    1.0523, 1.0594, 1.0853, 1.1160, 1.1298;
    1.0569, 1.0655, 1.0704, 1.0738, 1.0768
];

% 节点名称
NODE_NAMES = {'Node1_vs_Node11', 'Node3_vs_Node11', 'Node6_vs_Node11'};
NODE_LABELS = {'Far (1-11)', 'Mid (3-11)', 'Near (6-11)'};

% 颜色配置
COLORS = lines(3);  % 使用MATLAB默认颜色循环

%% 创建网格
[X, Y] = meshgrid(ETA_MS, GFM_PERCENTS);

%% 图1：多节点对比折面图（单个3D图）
figure('Position', [100, 100, 1400, 900]);

hold on;
surf_handles = [];

% 绘制每个节点对的曲面
for i = 1:length(NODE_NAMES)
    node_pair = NODE_NAMES{i};
    Z = GAMMA_DATA.(node_pair);

    % 绘制曲面
    h = surf(X, Y, Z);
    set(h, 'FaceColor', COLORS(i, :), 'FaceAlpha', 0.7, ...
           'EdgeColor', 'k', 'LineWidth', 0.3, 'FaceLighting', 'gouraud');
    surf_handles = [surf_handles; h];

    % 添加数值标签（关键点）
    for gfm_idx = 1:length(GFM_PERCENTS)
        for eta_idx = 1:length(ETA_MS)
            eta_val = ETA_MS(eta_idx);
            gfm_val = GFM_PERCENTS(gfm_idx);

            % 只标注关键点
            if (ismember(eta_val, [50, 100]) && ismember(gfm_val, [40, 60, 80]))
                z_val = Z(gfm_idx, eta_idx);
                text(eta_val, gfm_val, z_val + 0.01, ...
                     sprintf('%.3f', z_val), ...
                     'HorizontalAlignment', 'center', ...
                     'FontSize', 6, 'FontWeight', 'bold');
            end
        end
    end
end

hold off;

% 设置坐标轴
xlabel('Time Delay \eta (ms)', 'FontSize', 14, 'Interpreter', 'latex');
ylabel('GFM Penetration (\%)', 'FontSize', 14, 'Interpreter', 'latex');
zlabel('Coordination Gain \Gamma_\eta', 'FontSize', 14, 'Interpreter', 'latex');

set(gca, 'XTick', ETA_MS, 'YTick', GFM_PERCENTS, 'ZLim', [1.0, 1.2]);
grid on;
view(45, 25);

% 标题
title({'Multi-Scale Coordination Dynamics:', ...
       '\Gamma_\eta(\eta, \mathrm{GFM}\%) Across Node Pairs'}, ...
      'FontSize', 16, 'FontWeight', 'bold', 'Interpreter', 'latex');

% 添加参考平面（Γ=1.05和Γ=1.10）
hold on;
xx = linspace(10, 200, 2);
yy = linspace(20, 100, 2);
[XX, YY] = meshgrid(xx, yy);

% Γ=1.05平面
ZZ1 = ones(size(XX)) * 1.05;
h1 = surf(XX, YY, ZZ1);
set(h1, 'FaceColor', 'green', 'FaceAlpha', 0.1, 'EdgeColor', 'none');
text(10, 20, 1.06, '\Gamma=1.05 (Moderate)', ...
     'Color', 'green', 'FontSize', 10, 'FontWeight', 'bold', 'Interpreter', 'latex');

% Γ=1.10平面
ZZ2 = ones(size(XX)) * 1.10;
h2 = surf(XX, YY, ZZ2);
set(h2, 'FaceColor', 'red', 'FaceAlpha', 0.1, 'EdgeColor', 'none');
text(10, 20, 1.11, '\Gamma=1.10 (Strong)', ...
     'Color', 'red', 'FontSize', 10, 'FontWeight', 'bold', 'Interpreter', 'latex');

hold off;

% 添加图例
legend_labels = cell(1, length(NODE_NAMES));
for i = 1:length(NODE_NAMES)
    legend_labels{i} = NODE_LABELS{i};
end
lg = legend(surf_handles, legend_labels, 'Location', 'northwest', 'FontSize', 11);
set(lg, 'Box', 'on', 'BoxFaceColor', 'white', 'EdgeColor', 'black');

% 颜色条
cb = colorbar;
ylabel(cb, '\Gamma Value', 'FontSize', 12, 'Interpreter', 'latex');
caxis([1.0, 1.2]);

% 保存
output_dir = 'D:\82261\KoopmanLab-main\KoopmanLab-main\results';
saveas(gcf, fullfile(output_dir, 'gamma_3d_surfaces_multi_nodes.png'));
saveas(gcf, fullfile(output_dir, 'gamma_3d_surfaces_multi_nodes.fig'));
fprintf('✓ 3D折面图已保存\n');

%% 图2：分节点折面子图（三个3D子图）
figure('Position', [100, 100, 1800, 600]);

for idx = 1:length(NODE_NAMES)
    subplot(1, 3, idx);

    node_pair = NODE_NAMES{idx};
    Z = GAMMA_DATA.(node_pair);

    % 绘制曲面
    surf(X, Y, Z);
    shading interp;
    colormap(jet);
    caxis([1.0, 1.2]);

    % 找最优点
    [max_gamma, max_idx] = max(Z(:));
    [gfm_max_idx, eta_max_idx] = ind2sub(size(Z), max_idx);
    max_gfm = GFM_PERCENTS(gfm_max_idx);
    max_eta = ETA_MS(eta_max_idx);

    % 标注最优点
    hold on;
    plot3(max_eta, max_gfm, max_gamma, 'r*', 'MarkerSize', 15, ...
         'LineWidth', 2, 'MarkerFaceColor', 'r');
    text(max_eta, max_gfm, max_gamma + 0.02, ...
         sprintf('Max: \\Gamma=%.3f', max_gamma), ...
         'HorizontalAlignment', 'center', 'FontSize', 9, ...
         'FontWeight', 'bold', 'Color', 'r', 'Interpreter', 'latex');
    hold off;

    % 设置坐标轴
    xlabel('\eta (ms)', 'FontSize', 11, 'Interpreter', 'latex');
    ylabel('GFM (\%)', 'FontSize', 11, 'Interpreter', 'latex');
    zlabel('\Gamma_\eta', 'FontSize', 11, 'Interpreter', 'latex');

    set(gca, 'XTick', ETA_MS, 'YTick', GFM_PERCENTS, 'ZLim', [1.0, 1.2]);
    grid on;
    view(45, 20);

    % 标题
    title({NODE_LABELS{idx}, ...
           sprintf('Max \\Gamma=%.3f at %d%% GFM, \\eta=%dms', ...
                   max_gamma, max_gfm, max_eta)}, ...
          'FontSize', 11, 'FontWeight', 'bold', 'Interpreter', 'latex');

    % 添加参考线
    hold on;
    plot3([10, 200], [20, 100], [1.05, 1.05], 'g--', 'LineWidth', 1.5);
    plot3([10, 200], [20, 100], [1.10, 1.10], 'r--', 'LineWidth', 1.5);

    % 参考线图例
    legend({'\Gamma=1.05', '\Gamma=1.10'}, 'FontSize', 9, ...
           'Location', 'northwest', 'Interpreter', 'latex');
    hold off;
end

% 总标题
sgtitle('Coordination Gain \Gamma_\eta vs Time Delay and GFM Penetration', ...
        'FontSize', 14, 'FontWeight', 'bold', 'Interpreter', 'latex');

% 保存
saveas(gcf, fullfile(output_dir, 'gamma_3d_surfaces_subplot.png'));
saveas(gcf, fullfile(output_dir, 'gamma_3d_surfaces_subplot.fig'));
fprintf('✓ 3D折面子图已保存\n');

fprintf('\n所有图表生成完成！\n');
fprintf('保存位置: %s\n', output_dir);
