% SmartOCR Studio - Demonstration compatible avec MATLAB R2018a.
% Detection des mots par OCR (pas detectTextCRAFT).
clear; clc;
[fichier, dossier] = uigetfile({'*.png;*.jpg;*.jpeg;*.tif;*.tiff','Images'}, ...
    'Choisir une image OCR');
if isequal(fichier,0)
    return;
end
I = imread(fullfile(dossier,fichier));
if size(I,3) == 3
    G = rgb2gray(I);
else
    G = I;
end
G = im2uint8(G);
angle = input('Angle correctif en degres (0 si image droite) : ');
if isempty(angle), angle = 0; end
assert(isnumeric(angle) && isscalar(angle) && isfinite(angle), 'Angle invalide');

modes = {'Original','Sans redressement','Sans binarisation','Complet'};
figure('Name','SmartOCR - MATLAB R2018a','NumberTitle','off');
for k = 1:numel(modes)
    tic;
    switch k
        case 1
            J = I;
        case 2
            J = imbinarize(G,'adaptive','ForegroundPolarity','dark');
        case 3
            J = imcomplement(imrotate(imcomplement(G),angle,'bilinear','loose'));
        case 4
            R = imcomplement(imrotate(imcomplement(G),angle,'bilinear','loose'));
            J = imbinarize(R,'adaptive','ForegroundPolarity','dark');
    end
    res = ocr(im2uint8(J));
    duree = toc;
    fprintf('\n=== %s | %.3f s ===\n',modes{k},duree);
    disp(res.Text);
    fprintf('Nombre de zones de mots : %d\n',size(res.WordBoundingBoxes,1));
    subplot(2,2,k); imshow(J); hold on;
    for b = 1:size(res.WordBoundingBoxes,1)
        rectangle('Position',res.WordBoundingBoxes(b,:),'EdgeColor','g','LineWidth',1);
    end
    title(sprintf('%s - %.2f s',modes{k},duree)); hold off;
end
