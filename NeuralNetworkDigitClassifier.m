% LOAD TRAINING AND TESTING DATA


[XTrain4D, YTrain] = digitTrain4DArrayData; % [28x28x1_channelx5000_images]
[XTest4D,  YTest] = digitTest4DArrayData;   % [labels 0-9]

% Convert training data to high-dimensional vectors
XTrain = reshape(XTrain4D, [], size(XTrain4D,4))';  % [numTrain × 784]
XTest  = reshape(XTest4D, [], size(XTest4D,4))';    % [numTest × 784]

% Transpose the input matrix so that each column is a sample
XTrainNN = XTrain';  % 784 × 5000
XTestNN  = XTest';   % 784 × 1000

% Normalize pixel values to 0-1
XTrainNN = XTrainNN / 255;
XTestNN  = XTestNN / 255;


% Convert categorical codes to integer codes
YTrain_numeric = double(YTrain);
YTest_numeric = double(YTest);


% One-hot encode labels
numClasses = 10;
YTrainNN = full(ind2vec(double(YTrain)', numClasses));  % 10 × 5000
YTestNN  = full(ind2vec(double(YTest)', numClasses));   % 10 × 1000


% CREATE NEURAL NETWORK


% Neural network variables
%inputSize = 784;
hiddenLayers = [100, 50];
%outputSize = numClasses;

% Create feedforward network with 2 hidden layers
% Network should use softmax for final layer and cross entropy for loss
net = patternnet(hiddenLayers);

% Set hidden layers activation functions to sigmoid
for i = 1:length(net.layers)-1
    net.layers{i}.transferFcn = 'logsig';
end

% Configure network with training data
net = configure(net, XTrainNN, YTrainNN);


% TRAIN NEURAL NETWORK


% Start timer
tic

% Train the network
net.trainFcn = 'trainscg';       % batch gradient descent with momentum
net.trainParam.epochs = 500;     % number of epochs
[net, tr] = train(net, XTrainNN, YTrainNN);

% Stop the timer!!!
trainingTime = toc;
fprintf('Training took %.2f seconds.\n', trainingTime);


% TEST NEURAL NETWORK


YTestPred = net(XTestNN);  % 10 × 1000 matrix where each column is the output of the network for a testing sample
[~, predictedLabels] = max(YTestPred, [], 1);  % vector with each number being 1–10

% Print neural network accuracy on testing data
accuracy = sum(predictedLabels == YTest_numeric') / length(YTest_numeric);
fprintf('Test accuracy: %.2f%%\n', accuracy*100);