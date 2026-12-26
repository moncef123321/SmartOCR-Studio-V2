function ocr_file(inputFile, outputFile, mode)
% MATLAB R2024b+ recommended; install Computer Vision, Image Processing,
% Deep Learning toolboxes and Computer Vision Toolbox Model for Text Detection.
I=imread(inputFile); t=tic; angle=0;
if ~strcmp(mode,'Original')
    G=im2gray(I); G=medfilt2(G);
    if ~strcmp(mode,'Sans redressement')
        E=edge(G,'Canny'); [H,T,R]=hough(E); P=houghpeaks(H,12);
        L=houghlines(E,T,R,P,'FillGap',20,'MinLength',25); A=[];
        for k=1:numel(L)
            d=L(k).point2-L(k).point1; a=mod(atan2d(d(2),d(1))+90,180)-90;
            if abs(a)<=20, A(end+1)=a; end %#ok<AGROW>
        end
        if ~isempty(A), angle=median(A); end
        % Invert background during rotation to fill uncovered pixels white.
        G=imcomplement(imrotate(imcomplement(G),angle,'bilinear','crop'));
    end
    if ~strcmp(mode,'Sans binarisation')
        I=im2uint8(imbinarize(G,'adaptive','ForegroundPolarity','dark','Sensitivity',0.45));
    else, I=G; end
end
prep=toc(t); t=tic;
B=detectTextCRAFT(I,CharacterThreshold=0.3,ExecutionEnvironment='cpu');
if isempty(B)
    txt=''; W=zeros(0,4);
else
    B=sortrows(B,[2 1]);
    % CRAFT supplies word ROIs to the recognition engine.
    r=ocr(I,B,LayoutAnalysis='Word');
    txt=strjoin(string({r.Text}),' '); W=vertcat(r.WordBoundingBoxes);
end
seconds=toc(t);
% Convert MATLAB [x y width height] to zero-based xyxy and invert rotation.
W=toOriginal(W,angle,size(I)); B=toOriginal(B,angle,size(I));
S=struct('text',txt,'boxes',W,'craft_boxes',B,'seconds',seconds,'preprocess_seconds',prep,'angle',angle);
fid=fopen(outputFile,'w','n','UTF-8'); assert(fid~=-1); fwrite(fid,jsonencode(S),'char'); fclose(fid);
end
function out=toOriginal(B,a,sz)
out=zeros(size(B)); cx=(sz(2)-1)/2; cy=(sz(1)-1)/2;
for j=1:size(B,1)
 x=B(j,1)-1; y=B(j,2)-1; X=x+B(j,3); Y=y+B(j,4);
 p=[x y;X y;X Y;x Y]-[cx cy]; q=p*[cosd(a) sind(a);-sind(a) cosd(a)]+[cx cy];
 out(j,:)=[min(q(:,1)) min(q(:,2)) max(q(:,1)) max(q(:,2))];
end
end
