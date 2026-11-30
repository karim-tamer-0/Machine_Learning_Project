# **Analysis**
We loaded the CSV file into the variable cc and started inspecting and analyzing the data.

Initially, we set our goal to identify customer segments, understand how customers relate to each other, and group similar customers into clusters. Later, we can use these clusters to determine which customer segments are most important to the hotel, which ones generate more revenue and why, what makes those customers happier, and what they look for in our hotel.

At the beginning, we excluded some features that did not seem to contribute to our goal, such as IsCanceled, AssignedRoomType, BookingChanges, ArrivalDateYear, ArrivalDateWeekNumber, ReservationStatus, ReservationStatusDate, Agent, and ADR.

We might use ADR later to assess the clusters and understand which customer segments generate more revenue. However, we decided not to use it for training because our goal is to identify similarities between customers based on their booking information, rather than grouping them based on the revenue they generate.

These excluded features either represent an outcome of the booking or contain information that could make the model's job easier in a way that does not help us achieve our actual goal.

After analyzing the remaining data, as shown in the analysis notebook, we found some columns with very low variance, where almost all rows had the same value. These columns were not expected to contribute much to distinguishing between customers. Examples include IsRepeatedGuest, PreviousCancelations, PreviousBookingNotCanceled, DepositType, Company, DaysInWaitingList, and RequiredCarParkingSpaces.

A lot of the analysis was done using the same function while changing the columns being analyzed. Therefore, it might look like we only analyzed one column in the notebook, but we actually repeated the analysis for all the columns we had.

Now that the initial analysis is complete, we can move on to processing the data.



# Data Processing

## Feature Encoding

After selecting the features that we want to use for K-Means, we started converting the categorical features into numerical values.

We used One-Hot Encoding for the following features:
- Meal
- MarketSegment
- DistributionChannel
- ReservedRoomType
- CustomerType

Each category was converted into its own column containing 0s and 1s. This allows us to represent categorical values numerically without assigning arbitrary numerical rankings to them.

For the Country feature, we found that it contained 166 unique categories. Instead of creating a column for every country, we decided to keep the 15 most frequent countries as separate categories and group the remaining countries into an "Other" category.

We then applied One-Hot Encoding to the resulting Country categories.

For ArrivalDateMonth, we used sine and cosine transformations to represent the cyclical nature of the months. This resulted in two new features:
- Month_sin
- Month_cos

We also included ArrivalDateDayOfMonth as a numerical feature without applying any encoding, since we decided to keep its original values.

## Creating the K-Means Dataset

The preprocessing script selects seven numerical features, two cyclical month features,
and one-hot encoded categories. It keeps bookings with `Adults > 0`, leaving 78,940 rows.
Missing `Children` values are treated as zero.

Babies are incorporated into `Children`: any positive `Babies` value adds exactly one,
regardless of the number of babies. Zero babies add nothing. The standalone `Babies`
column is not included in the clustering matrix, and high baby counts do not remove rows.

## Outliers and Scaling

The IQR rule clips `StaysInWeekNights` and `StaysInWeekendNights`. `LeadTime` is
transformed with `log1p`. Constant and near-constant features (more than 99.9% of rows
with the same value) are removed. `StandardScaler` is fitted to the remaining numerical
features; one-hot and cyclical features are left unscaled.

## Final Clustering Dataset

The generated `outputs/Clustering/kmeans_cleaned_scaled.csv` contains 78,940 rows and
49 features with no missing values. It includes seven scaled numerical features, the two
cyclical month features, and the remaining one-hot features after constant/near-constant
columns are removed. The fitted scaler is saved alongside the CSV.

We saved the resulting dataset as `kmeans_cleaned_scaled.csv`.

This file will be used as the input dataset for the K-Means clustering experiments.