%% ------ Calculate Pseudo-Coherence Coefficient ------
clear all;
clc;

%% Step 1: Calculate wrapped phase values
% Read images
I1 = imread('C:Pre-optimization sample样本\11.BMP');
I2 = imread('C:Pre-optimization sample样本\22.BMP');
I3 = imread('C:Pre-optimization sample样本\33.BMP');
I4 = imread('C:Pre-optimization sample样本\44.BMP');

% Convert to grayscale
I1 = im2gray(I1);
I2 = im2gray(I2);
I3 = im2gray(I3);
I4 = im2gray(I4);

Igama1 = double(I1);
Igama2 = double(I2);
Igama3 = double(I3);
Igama4 = double(I4);

%% Read mask image
I = imread('C:Pre-optimization sample样本\0000.BMP');
I = I(:,:,1);
roibanzi = zeros(size(I)); % roibanzi is the mask
roibanzi(I~=0) = 1;

%% Four-step phase shifting to obtain wrapped phase map
[M, N] = size(I1);
XW0 = zeros(M, N);

for i = 1:M
    for j = 1:N
        faiij = atan2((Igama4(i,j)*sin(pi*2) + Igama2(i,j)*sin(pi) + ...
                       Igama1(i,j)*sin(pi/2) + Igama3(i,j)*sin(pi*3/2)), ...
                      (Igama4(i,j)*cos(pi*2) + Igama2(i,j)*cos(pi) + ...
                       Igama1(i,j)*cos(pi/2) + Igama3(i,j)*cos(pi*3/2)));
        XW0(i,j) = faiij; % atan2(a,b) is four-quadrant inverse tangent
    end
end

% Alternative calculation (commented out)
% XW0 = atan2((Igama2-Igama4), (Igama1-Igama3)); % Calculate wrapped phase

XW0 = XW0 .* roibanzi;
figure(1);
imagesc(XW0);
colormap gray; % XW0 is the wrapped phase map from four-step method
title('Wrapped Phase Map');

%% Calculate pseudo-coherence coefficient
k = 3; % Neighborhood window size
[M, N] = size(XW0);
W = ones(M, N);

for i = 2:M-1
    for j = 2:N-1
        % Calculate sum of cosine and sine values in the local neighborhood
        a(i,j) = cos(XW0(i-1,j-1)) + cos(XW0(i,j-1)) + cos(XW0(i+1,j-1)) + ...
                 cos(XW0(i-1,j))   + cos(XW0(i,j))   + cos(XW0(i+1,j)) + ...
                 cos(XW0(i-1,j+1)) + cos(XW0(i,j+1)) + cos(XW0(i+1,j+1));
        
        b(i,j) = sin(XW0(i-1,j-1)) + sin(XW0(i,j-1)) + sin(XW0(i+1,j-1)) + ...
                 sin(XW0(i-1,j))   + sin(XW0(i,j))   + sin(XW0(i+1,j)) + ...
                 sin(XW0(i-1,j+1)) + sin(XW0(i,j+1)) + sin(XW0(i+1,j+1));

        % Calculate weight (pseudo-coherence coefficient)
        W(i,j) = sqrt(a(i,j).^2 + b(i,j).^2) / (k^2);
    end
end

% Calculate average only where roibanzi == 1
W_masked = W(roibanzi == 1);
average_value1 = mean(W_masked);

% Display average value
fprintf('Average pseudo-coherence coefficient (within mask): %.4f\n', average_value1);

% Set mask region to NaN for display
W(roibanzi == 0) = NaN;

figure(2);
imagesc(W);
colormap jet;
axis off;
title('Pseudo-Coherence Coefficient (Initial)');

%% —— Display pseudo-coherence coefficient map with colorbar below ——
W(roibanzi == 0) = NaN; % Ensure NaN outside mask

figure('Color', 'white', 'Position', [200 200 600 500]); % White background, adjustable size

% Main plot
imagesc(W);
colormap(jet(256));
axis image;
axis off;

% Set NaN to display as white
set(gca, 'Color', 'white');
cmap = colormap;
cmap(1, :) = [1 1 1]; % NaN corresponds to white
colormap(cmap);

% Key: place colorbar directly below the figure
cb = colorbar('southoutside'); % southoutside = below, outside
cb.Label.String = 'Pseudo-Coherence Coefficient';
cb.Label.FontSize = 12;
cb.FontSize = 11;

% Adjust main plot position to make room for colorbar
pos = get(gca, 'Position');
pos(4) = pos(4) * 0.78; % Reduce main plot height
set(gca, 'Position', pos);

% Optional: add title
title('Pseudo-Coherence Coefficient Map', 'FontSize', 14, 'FontWeight', 'bold');

% Optional: make colorbar same width as plot for better appearance
cb.Position(3) = 0.6; % Colorbar width
cb.Position(1) = 0.2; % Center colorbar horizontally

%% Display average value on figure
annotation('textbox', [0.15, 0.02, 0.7, 0.05], ...
           'String', sprintf('Average pseudo-coherence coefficient: %.4f', average_value1), ...
           'HorizontalAlignment', 'center', ...
           'FontSize', 11, ...
           'EdgeColor', 'none');

