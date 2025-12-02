% This code evaluates the test set.
predictions = zeros(200,1);

% loop through the test set, figure out the predicted number
for i = 1:200

testing_vector=test(i,:);

% Extract the centroid that is closest to the test image
[prediction_index, vec_distance]=assign_vector_to_centroid(testing_vector,centroids);

%predicting the numerical value of each 
predictions(i) = centroid_labels(prediction_index);

end

% DESIGN AND IMPLEMENT A STRATEGY TO SET THE outliers VECTOR
% outliers(i) should be set to 1 if the i^th entry is an outlier
% otherwise, outliers(i) should be 0
outliers = zeros(200, 1);
distances = zeros(200, 1);

for i = 1:200
    [~, dist] = assign_vector_to_centroid(test(i,1:784), centroids); %Finding the distance between each vector in the test set and its corresponding centroid
    distances(i) = dist; %storing these distances in a 200x1 vector named "distances"
end

outlier_threshold = mean(distances) + 1.28*std(distances); %setting an outlier threshold based on the mean and standard deviation of "distances"

for i=1:200
    outliers(i) = distances(i) > outlier_threshold; %flagging distance values greater than the threshold as outliers
end


% MAKE A STEM PLOT OF THE OUTLIER FLAG
figure;
stem(outliers);
xlabel('Index');
ylabel('Flag');
title('Outliers');

% The following plots the correct and incorrect predictions
figure;
plot(correctlabels,'o');
hold on;
plot(predictions,'x');
title('Predictions');
xlabel('Index of Image');
ylabel('Actual/Guessed Number of Image');

% The following line provides the number of instances where and entry in correctlabel is
% equal to the corresponding entry in prediction

sum(correctlabels==predictions)

function [index, vec_distance] = assign_vector_to_centroid(data,centroids)
    minDistance = inf; %Set the minimum distance to infinity
    minIndex = 0; %Variable keeps track of the centroid the vector is assigned to

    for i = 1:size(centroids,1) %Goes through each centroids and calculates the distance from the representative to the vector
        
        dist = norm(data(1,1:784) - centroids(i,1:784));  %Finds the distance
        if dist < minDistance %Checks if the distance is less than the current minimum distance
            minDistance = dist; %Reassigns distance and cluster grouping if the new centroid has a smaller distance
            minIndex = i;
        end
    end

    index = minIndex; %Returns both the cluster number and distance
    vec_distance = minDistance;
end

