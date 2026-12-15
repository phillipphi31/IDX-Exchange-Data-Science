# Housing Prediction Model

### Overview

In this repository, we attempt to process and clean historical housing data in order to create various machine learning models aimed at predicting the final selling price of single family residence homes in California. We do not account for days on the market or other market related factors, we only make predictions based on readily available features of the house, such as lot size and number of bathrooms. Our created models are linear regression, decision tree, random forest, XGBoost, and LightGBM. 

### Dataset Source

Our training and test datasets were obtained through the California Regional MLS, extracting information from February 2025 - April 2026. We utilized both listings and sold datasets, merging the two sources to create one cohesive table. It is important to note that not all of the records were clean, and there were clear errors within many of the rows, so further preprocessing may be needed to improve performance and reliability.

### Preprocessing

After choosing our desired predictors from the available features, and combining the listing and sold datasets, we had to remove duplicate columns that were present in the listing data. We had to get rid of the FireplacesTotal feature since it exclusively contained missing values, which conflicted with the results from FireplaceYN. Furthermore, some homes contained closing price conflicts between the two datasets, so they were removed from our data since there was no definitive way to determine the correct value, we had our suspicions but nothing concrete. Many lot sizes were concerningly small or large, requiring manual auditing to determine needed actions. Missing values from YearBuilt, LotSizeSquareFeet, LivingArea, Longitude, Latitude, BathroomsTotalInteger, GarageSpaces, and ParkingTotal were removed since they comprised a relatively small subset of our data, and we thought it was better to remove them than impute them incorrectly. BedroomsTotal, LivingArea, LotSizeSquareFeet with values of 0 were also removed for similar reasons. For categorical encoding, we changed yes/no columns to 1/0, replaced missing GarageSpaces and ParkingTotal with the median value, and performed target encoding on the city feature. Finally, we split the data into training, validation, and test sets.

Afterwards, we implemented geospatial analysis on the previously cleaned datasets, introducing details about surrounding school districts for each home, and we did separate training on these sets.

### Models Tested

We tested linear regression, decision tree, random forest, XGBoost, and LightGBM models. With regard to our geospatial analysis version, the linear regression and decision tree models performed the worst since they had the worst metrics for R^2, MdAPE, MAPE, MedAE, MAE, and RMSE. There is a significant jump in test results with our Random Forest, XGBoost, and LightGBM models, each performing with an R^2 value of at least 0.77. 

Our final model was LightGBM because our validation set testing showed the most promising results with it, and our R^2, MdAPE, MAPE, MedAE, MAE, and RMSE results were 0.8066, 7.59, 11.76, 68538.32, 183832.25, and 609331.81, respectively.


