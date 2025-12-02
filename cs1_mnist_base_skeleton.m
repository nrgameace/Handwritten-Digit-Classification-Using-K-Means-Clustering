%ESE
clear all;
close all;

% Initialize Data Set
% These next lines of code read in two sets of MNIST digits that will be used for training and testing respectively.

% training set (1500 images)
train = csvread('mnist_train_1500.csv');
trainsetlabels = train(:,785);
train = train(:,1:784);
train(:,785)=zeros(1500,1);

% testing set (200 images with 11 outliers)
test = csvread('mnist_test_200_woutliers.csv');
% store the correct test labels
correctlabels = test(:,785);
test=test(:,1:784);

% zero out labels in test to add prediction
test(:,785)=zeros(200,1);


figure;
colormap('gray'); % this tells MATLAB to depict the image in grayscale

k=j; % setting k equal to a variable j, allowing us to test different k values
max_iter=100; % set the number of iterations of the algorithm



% Initialize an array that will store k-means cost at each iteration
final_cost=zeros(40,1);

% This for-loop enacts the k-means algorithm
  for j=1:40 %setting the values of j to be tested
    cost_iteration = zeros(max_iter, 1); %create cost_iteration array
    centroids=initialize_centroids(train,j); %initialize centroids
    for iter=1:max_iter
        for r = 1:size(train,1)
        [index, distance] = assign_vector_to_centroid(train(r,1:784), centroids); %assign vectors to centroids
        train(r,785) = index; %set the 785th element as the cluster index number
        end
    
    centroids = update_Centroids(train, j); %iterating the centroids

    cost = 0; % the initial cost is 0
       for r = 1:size(train,1)
        cluster_id = train(r,785); %extracting the cluster index number
        cost = cost + norm(train(r,1:784) - centroids(cluster_id,:))^2; %calculating Jclust part 1
       end
    cost = cost/size(train,1); %calculating Jclust part 2
    cost_iteration(iter) = cost; %setting the cost iteration for that particular iteration as the cost calculated
    end
final_cost(j,1) = cost_iteration(100,1); %extracting the final cost of each iteration
end
[~, cost_index] = min(final_cost); %finding the index number of the minimum
k = cost_index %setting k equal to the index number found plus a constant (our starting j value minus two to find k in the specified range of j)



% This section of code plots the k-means cost as a function of the number
% of iterations

figure;

plot(1:max_iter, cost_iteration, '-o');
xlabel('Iteration');
ylabel('Cost');
title('K-means Cost v Iteration');


% This next section of code will make a plot of all of the centroids
% Again, use help <functionname> to learn about the different functions
% that are being used here.

figure;
colormap('gray');

plotsize = ceil(sqrt(k));

for ind=1:k
    
    centr=centroids(ind,[1:784]);
    subplot(plotsize,plotsize,ind);
    
    imagesc(reshape(centr,[28 28])');
    title(strcat('Centroid ',num2str(ind)))

end


%Function to calculate intial centroids based on distance from each other

function y = initialize_centroids(data, num_centroids)

    [n, ~] = size(data);                 % n = number of rows, d = 785
    centroids = zeros(num_centroids, 784); % only 1:784 matter
    
    % Step 1: pick the first centroid randomly
    first_idx = randi(n);
    centroids(1,:) = data(first_idx,1:784);  % only columns 1:784
    
    % Step 2: loop until all centroids are chosen
    k = 2;
    while k <= num_centroids
    
        nearest_dist = zeros(n,1);  % preallocate
    
        % Compute distance from each point to nearest chosen centroid
        for i = 1:n
            min_dist = inf;
            for j = 1:(k-1)
                dist = norm(data(i,1:784) - centroids(j,:)); % only columns 1:784
                if dist < min_dist
                    min_dist = dist;
                end
            end
            nearest_dist(i) = min_dist;
        end
    
        % Convert distances to probabilities
        probability = nearest_dist.^2 / sum(nearest_dist.^2);
    
        % Pick next centroid based on probability
        next_idx = randsample(1:n, 1, true, probability);
        centroids(k,:) = data(next_idx,1:784); % only columns 1:784
    
        k = k + 1; % move to the next centroid
    end
    
    y = centroids; %Return the matrix of centroids

end

% Function to pick the Closest Centroid using norm/distance

function [index, vec_distance] = assign_vector_to_centroid(data,centroids)

    minDistance = inf; %Set the initial minimum distance to infinity
    minIndex = 0; %Declare a variable to record the index of the lowest number

    for i = 1:size(centroids,1) %Iterate through all the centroids
        dist = norm(data - centroids(i,:));  %Calculates the distance between the two centroids
        if dist < minDistance %Checks if the new distance is smaller than the previous minimum
            minDistance = dist; %Reassigns variables if true
            minIndex = i;
        end
    end

    index = minIndex; %Returns the assigned centroid of the vector
    vec_distance = minDistance; %Returns the distance between the vector and the centroids
end


% Function to compute new centroids using the mean of the vectors currently assigned to the centroid.
function new_centroids = update_Centroids(data, K)
    centroids = zeros(K, size(data,2)-1); %Create a matrix to hold the centroids with the appropriate size
    
    for i = 1:K
            
        cluster_vectors = data(data(:,785) == i, :); %Get all the vectors in the cluster
    
        if isempty(cluster_vectors)
            centroids(i, :) = zeros(1, size(data, 2)-1); %Case for if the cluster is empty which assigns a zero vector as a centroid
        else
         
            mean_vector = mean(cluster_vectors(:, 1:784), 1); %Assigns the centroid as the mean of all the vectors in the cluster
            centroids(i, :) = mean_vector;
        end
    end
    
    new_centroids = centroids; %Returns the array of centroids
end