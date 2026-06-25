%%------Calculate pseudo-coherence coefficient------
clear all;
clc;
%% First calculate the wrapped phase values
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
roibanzi(I~=0)=1;
%% Four-step phase shifting to obtain wrapped phase map
[M,N] = size(I1);
XW0 = zeros(M,N);
for i = 1:M
    for j = 1:N
            faiij = atan2((Igama4(i,j)*sin(pi*2)+Igama2(i,j)*sin(pi)+Igama1(i,j)*sin(pi/2)+Igama3(i,j)*sin(pi*3/2)),...
                (Igama4(i,j)*cos(pi*2)+Igama2(i,j)*cos(pi)+Igama1(i,j)*cos(pi/2)+Igama3(i,j)*cos(pi*3/2)));
            XW0(i,j) = faiij; % atan2(a,b) is the 4-quadrant arctangent
    end
end
% XW0 = atan2((Igama2-Igama4),(Igama1-Igama3)); % Calculate wrapped phase values
XW0 = XW0.*roibanzi;
figure(1),imagesc(XW0);colormap gray; % XW0 is the wrapped phase map from four-step method
%% Calculate pseudo-coherence coefficient
k = 3; % Neighborhood window size
[M, N] = size(XW0);
W = ones(M, N);
for i = 2:M-1
    for j = 2:N-1
        % Calculate the sum of cosine and sine values in the local direction
        a(i,j) = cos(XW0(i-1,j-1)) + cos(XW0(i,j-1)) + cos(XW0(i+1,j-1)) + cos(XW0(i-1,j)) + cos(XW0(i,j)) + cos(XW0(i+1,j)) + cos(XW0(i-1,j+1)) + cos(XW0(i,j+1)) + cos(XW0(i+1,j+1));
        b(i,j) = sin(XW0(i-1,j-1)) + sin(XW0(i,j-1)) + sin(XW0(i+1,j-1)) + sin(XW0(i-1,j)) + sin(XW0(i,j)) + sin(XW0(i+1,j)) + sin(XW0(i-1,j+1)) + sin(XW0(i,j+1)) + sin(XW0(i+1,j+1));

        % Calculate the weight
        W(i,j) = sqrt(a(i,j).^2 + b(i,j).^2) / (k^2);
    end
end
% Calculate the mean value only at positions where roibanzi == 1
W_masked = W(roibanzi == 1);
average_value1 = mean(W_masked);

% Calculate the mean value
% average_value1 = sum(W(:)) / numel(W);

% W = W*100;
W(roibanzi==0)=nan;
figure(2);
imagesc(W);colormap jet; 

axis off;
%% CV model
%--Read image--
% Img=double(W);
% Img=imresize(Img,[100,100]);
% 
% [nx,ny]=size(W);
% 
% %--Set the initial curve C as a circle--
% ic=floor(nx/2);         % Calculate the center of the initial circular curve
% jc=floor(ny/2);
% r=ic/2;                 % Radius of the circular curve
% 
% %%--Initialize u as the distance function, i.e., the initial level set function--
% u = zeros([nx,ny]);     
% for i=1:nx
%     for j=1:ny
%         u(i,j)= r-sqrt((i-ic).^2+(j-jc).^2);
% %         u(i,j)= (i-ic).^2+(j-jc).^2-r.^2;
%     end
% end
% 
% %%--Overlay the initial circular curve on the original image--
%             
% hold on;
% [c,h] = contour(u,[0 0],'r');
% figure(3),imagesc(Img);colormap gray;
% 
% 
% %%--Initialize parameters--
% epsilon=1.0;            % Heaviside function parameter setting
% nu=250;            % Weight of arc length
% delta_t=0.1;  % Time step
% nn=0;  % Initialize the number of output images
% 
% %%--Start iterative computation--
% for n=1:2000
%     %%--Compute the regularized Heaviside function--
%     H_u = 0.5*(1+(2/pi)*atan(u/epsilon));
% 
%     %%--Compute parameters c1 and c2 from the current u, representing the mean grayscale values of w1 and w2 respectively--
%     c1=sum(sum(H_u.*W))/sum(sum(H_u));
%     c2=sum(sum((1-H_u).*W))/sum(sum(1-H_u));
% 
% 
%     %%--Update u based on current c1 and c2--
%     delta_H = (1/pi)*epsilon./(epsilon^2+u.^2);    % Dirac function, derivative of Heaviside
%     m=delta_t*delta_H;     % Temporary parameter m stores the product of time step and delta function
%     %%--Compute weights of the four neighboring points--
%     C_1 = 1./sqrt(eps+(u(:,[2:ny,ny])-u).^2+0.25*(u([2:nx,nx],:)-u([1,1:nx-1],:)).^2);
%     C_2 = 1./sqrt(eps+(u-u(:,[1,1:ny-1])).^2+0.25*(u([2:nx,nx],[1,1:ny-1])-u([1,1:nx-1],[1,1:ny-1])).^2);
%     C_3 = 1./sqrt(eps+(u([2:nx,nx],:)-u).^2+0.25*(u(:,[2:ny,ny])-u(:,[1,1:ny-1])).^2);
%     C_4 = 1./sqrt(eps+(u-u([1,1:nx-1],:)).^2+0.25*(u([1,1:nx-1],[2:ny,ny])-u([1,1:nx-1],[1,1:ny-1])).^2);
%     C = 1+nu*m.*(C_1+C_2+C_3+C_4);
%     u = (u+nu*m.*(C_1.*u(:,[2:ny,ny])+C_2.*u(:,[1,1:ny-1])+C_3.*u([2:nx,nx],:)+C_4.*u([1,1:nx-1],:))+...
%         m.*((W-c2).^2-(W-c1).^2))./C;
% 
%     %%--Display the current curve and piecewise constant image every 200 iterations--
%     if mod(n,200)==0    
%         nn = nn+1;
%         f=Img;
%         f(u>0)=c1;
%         f(u<0)=c2;
%         figure(2+nn); subplot(1,2,1);imshow(f);
%         subplot(1,2,2); imshow(Img);
%         hold on;
%         [c,h] = contour(u,[0 0],'r');
%         hold off;
%     end
% end