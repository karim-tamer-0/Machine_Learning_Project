"""Prepare a numeric feature matrix for an exploratory Gaussian mixture model."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.preprocessing import PowerTransformer, StandardScaler


COUNT_FEATURES = [
    'LeadTime',
    'StaysInWeekendNights',
    'StaysInWeekNights',
    'Adults',
    'Children',
    'Babies',
    'PreviousCancellations',
    'PreviousBookingsNotCanceled',
    'RequiredCarParkingSpaces',
    'TotalOfSpecialRequests',
]
ZERO_FILLED_FEATURES = {'Children', 'Babies'}
MONTH_NUMBERS = {
    'January': 1,
    'February': 2,
    'March': 3,
    'April': 4,
    'May': 5,
    'June': 6,
    'July': 7,
    'August': 8,
    'September': 9,
    'October': 10,
    'November': 11,
    'December': 12,
}


def find_project_root():
    for candidate in Path(__file__).resolve().parents:
        if (candidate / '.env').is_file():
            return candidate
    raise FileNotFoundError('Could not locate the project .env file.')


def configured_path(project_root, key):
    value = os.getenv(key)
    if not value:
        raise RuntimeError(
            f"Missing required environment variable '{key}' in {project_root / '.env'}."
        )
    path = Path(value).expanduser()
    return path if path.is_absolute() else project_root / path


def prepare_gmm_features(bookings):
    """Build continuous, scaled inputs without one-hot categorical variables."""
    required_columns = set(COUNT_FEATURES) | {
        'ArrivalDateYear',
        'ArrivalDateMonth',
        'ArrivalDateDayOfMonth',
    }
    missing_columns = sorted(required_columns - set(bookings.columns))
    if missing_columns:
        raise ValueError(f'The source dataset is missing columns: {missing_columns}')

    counts = bookings[COUNT_FEATURES].apply(pd.to_numeric, errors='coerce')
    for column in COUNT_FEATURES:
        if (counts[column].dropna() < 0).any():
            raise ValueError(f"Expected non-negative values in '{column}'.")
        if column in ZERO_FILLED_FEATURES:
            counts[column] = counts[column].fillna(0)
        else:
            median = counts[column].median()
            if pd.isna(median):
                raise ValueError(f"Cannot impute '{column}': all values are missing.")
            counts[column] = counts[column].fillna(median)

    varying_count_columns = [
        column for column in COUNT_FEATURES if counts[column].nunique() > 1
    ]
    if not varying_count_columns:
        raise ValueError('No varying count features are available for the GMM.')

    count_transformer = PowerTransformer(
        method='yeo-johnson',
        standardize=True,
    )
    transformed_counts = pd.DataFrame(
        count_transformer.fit_transform(counts[varying_count_columns]),
        columns=varying_count_columns,
        index=bookings.index,
    )

    year = pd.to_numeric(bookings['ArrivalDateYear'], errors='coerce')
    day = pd.to_numeric(bookings['ArrivalDateDayOfMonth'], errors='coerce')
    month = (
        bookings['ArrivalDateMonth']
        .astype('string')
        .str.strip()
        .str.title()
        .map(MONTH_NUMBERS)
    )
    arrival_dates = pd.to_datetime(
        pd.DataFrame({'year': year, 'month': month, 'day': day}),
        errors='coerce',
    )
    if arrival_dates.isna().any():
        raise ValueError('Arrival date columns contain missing or invalid dates.')

    year_length = np.where(arrival_dates.dt.is_leap_year, 366.0, 365.0)
    annual_phase = 2 * np.pi * (arrival_dates.dt.dayofyear - 1) / year_length
    date_features = pd.DataFrame(
        {
            'ArrivalDateYear': year,
            'ArrivalSeasonSin': np.sin(annual_phase),
            'ArrivalSeasonCos': np.cos(annual_phase),
        },
        index=bookings.index,
    )
    date_features = date_features.apply(pd.to_numeric, errors='coerce')
    varying_date_columns = [
        column for column in date_features if date_features[column].nunique() > 1
    ]
    if not varying_date_columns:
        raise ValueError('No varying arrival-date features are available.')

    scaled_dates = pd.DataFrame(
        StandardScaler().fit_transform(date_features[varying_date_columns]),
        columns=varying_date_columns,
        index=bookings.index,
    )

    features = pd.concat([transformed_counts, scaled_dates], axis=1)
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError('The processed feature matrix contains non-finite values.')
    return features


def main():
    project_root = find_project_root()
    load_dotenv(project_root / '.env')

    input_path = configured_path(project_root, 'H2_original_dataset')
    if not input_path.is_file():
        raise FileNotFoundError(f'Input dataset does not exist: {input_path}')

    bookings = pd.read_csv(input_path)
    features = prepare_gmm_features(bookings)

    artifacts = project_root / 'artifacts'
    artifacts.mkdir(parents=True, exist_ok=True)
    output_path = artifacts / 'gmmpreprocessing.csv'
    features.to_csv(output_path, index=False)

    print(f'Input rows: {len(bookings):,}')
    print(f'Output shape: {features.shape}')
    print(f'Features: {", ".join(features.columns)}')
    print(f'GMM preprocessing saved to: {output_path}')


if __name__ == '__main__':
    main()