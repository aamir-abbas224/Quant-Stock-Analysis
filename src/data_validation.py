# %%
import pandas as pd
from pathlib import Path
import logging
from pandas.errors import EmptyDataError
from typing import Literal

# %%
PROJECT_ROOT = Path.cwd().parent

# top 20 csv files downloaded from nasdaq ticker
YFINANCE_PATH: Path = PROJECT_ROOT / "data" / "raw" / "yahoo_finance"

# 12 unique sector wise csv files
SECTOR_WISE_PATH: Path = (
    PROJECT_ROOT / "data" / "raw" / "yahoo_finance" / "sector_wise_csv"
)

# process folder path
PROCESSED_PATH: Path = PROJECT_ROOT / "data" / "processed"

first_20_path: Path = (
    PROJECT_ROOT / "data" / "processed" / "yahoo_finance" / "first_20_companies"
)


# %%
class MissingColumnsError(Exception):
    pass


# %%
def get_dataset(filepath: str | Path, file_num: int) -> pd.DataFrame:
    """Helper function to accessing csv files in directory

    Args:
        filepath (str): directory path to containing csv files
        file_num (int): list index number of the file list

    Returns:
        pd.DataFrame: pandas dataframe
    """
    # updated with pathlib
    dataset_dir = Path(filepath)
    csv_files = list(dataset_dir.glob("*.csv"))

    df = pd.read_csv(csv_files[file_num])

    return df


# %%
df = get_dataset(first_20_path, 0)


# %%
def validate_dataframe(dataset: pd.DataFrame) -> None:
    """Validate dataset in a function

    Args:
        dataset (pd.DataFrame): A pandas dataframe

    Raises:
        TypeError: raised if provided dataset is not a pandas dataframe
        EmptyDataError: raised if dataset is empty
    """

    if not isinstance(dataset, pd.DataFrame):
        raise TypeError(
            f"The arg {dataset} provided is not a pandas dataframe, got {type(dataset).__name__}"
        )

    if dataset.empty:
        raise EmptyDataError("The provided dataset is empty")


# %%
validate_dataframe(df)


# %%
def path_profile(directory_path: str | Path) -> dict:
    """A miscellaneous function to check the availability of csv files and their full directory(updated with Pathlib)

    Args:
        directory_path (str): path of the folder to inspect

    Returns:
        dict|None: returns a dictionary if all the directory or desired to be viewed else None
    """

    folder_metadata = {}

    if isinstance(directory_path, str):
        directory_path = Path(directory_path)

    csv_file_paths = list(directory_path.glob("*.csv"))

    folder_metadata = {
        "path_provided": directory_path,
        "csv_exists": bool(csv_file_paths),
        "number_of_files": len(csv_file_paths),
    }

    show_paths_input = str(input("Provide Yes/No for file paths : ")).strip().lower()

    match show_paths_input:
        case "yes":
            print(csv_file_paths)
        case "no":
            print("Operation Completed")
        case _:
            print("Operation Completed")

    return folder_metadata


# %%
def column_avail_check(
    dataset: pd.DataFrame,
    column_name: str,
) -> None:
    """A helper function raises error if the provided column is missing from the given dataset

    Args:
        dataset (pd.DataFrame): a pandas dataframe
        column_name (str): target column name to check if available

    Raises:
        MissingColumnsError: raises error if the column is missing

    Returns:
        _type_: _description_
    """
    if column_name not in dataset.columns:
        raise MissingColumnsError(
            f"The {column_name} provided is missing in the dataset"
        )

    return None


# %%
def data_profile(
    dataset: pd.DataFrame,
) -> dict:
    """Data profile of the whole dataset provided such as shape , size , memory usage etc

    Args:
        dataset (pd.DataFrame): a pandas OHLCV dataset

    Raises:
        EmptyDataError: If provided dataset is empty
        TypeError: if provided dataset is not a pandas dataframe

    Returns:
        dict: a dictionary with brief summary of data profile of the provided dataset
    """

    validate_dataframe(dataset)

    dataset_profile = {
        "shape": dataset.shape,
        "size": dataset.size,
        "column_names": dataset.columns.to_list(),
        "duplicate_columns": dataset.T.duplicated().sum(),
        "duplicate_rows": dataset.duplicated().sum(),
        "memory_usage_bytes": dataset.memory_usage(deep=True).sum(),
        "missing_values": dataset.isna().sum().sum(),
        "missing_values_pct": (
            dataset.isna().sum().sum() / dataset.size * 100 if dataset.size > 0 else 0
        ),
    }

    return dataset_profile


# %%
data_profile(df)


# %%
def column_profile(dataset: pd.DataFrame, column_name: str) -> dict:
    """Provides column profile of the column name provided with respect to the dataset

    Args:
        dataset (pd.DataFrame): a OHLCV stock dataset
        column_name (str): the target column name.

    Raises:
        MissingColumnsError: if the provided column name is not available in the dataset provided
        TypeError: if provided dataset if not a pandas dataframe
        EmptyDataError: if the provided dataset is empty

    Returns:
        dict: a dictionary containing "profile" of the column name provided
    """
    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=column_name)

    column_data_profile = {
        "column_name": column_name,
        "dtype": dataset[column_name].dtype,
        "max": dataset[column_name].max(),
        "min": dataset[column_name].min(),
        "num_of_unique": dataset[column_name].nunique(),
        "missing_values": dataset[column_name].isna().sum(),
        "missing_values_pct": dataset[column_name].isna().mean() * 100,
    }

    return column_data_profile


# %%
column_profile(df, "Date")

# %%
column_profile(df, "Close")


# %%
def index_profile(dataset: pd.DataFrame) -> dict:
    """Index Profile of the dataset provided

    Args:
        dataset (pd.DataFrame): pandas dataset

    Returns:
        dict: a dict containing info/summary of index profile of the dataset
    """

    validate_dataframe(dataset)

    index_profile = {
        "index_name": dataset.index.name,
        "index_type": type(dataset.index).__name__,
        "index_dtype": dataset.index.dtype,
        "index_unique": dataset.index.is_unique,
        "index_min": dataset.index.min() if len(dataset) > 0 else None,
        "index_max": dataset.index.max() if len(dataset) > 0 else None,
    }

    return index_profile


# %%
index_profile(df)


# %%
def convert_date(
    dataset: pd.DataFrame,
    errors: Literal["raise", "coerce"] = "coerce",
    date_column: str = "Date",
) -> pd.DataFrame:
    """Converts column containing 'Date' or custom column of dates in the dataset to pandas datetime format.
        Warning :  Using errors='coerce' converts invalid date values to NaT.

    Args:
        dataset (pd.DataFrame): The input pandas DataFrame.
        errors (Literal['raise', 'coerce']): Determines how invalid date values
        are handled. Defaults to 'coerce'.
        - 'raise': Raises an exception when an invalid date is encountered.
        - 'coerce': Converts invalid date values to NaT.
        date_column (str): the target column name to be converted to datetime pandas format.Default is "Date".

    Raises:
        EmptyDataError: raises error if dataset is empty
        KeyError: raises error if the date column is not present in the dataset

    Returns:
        pd.DataFrame: The DataFrame with the specified column converted to pandas datetime.
    """
    validate_dataframe(dataset)

    for col in dataset.columns:
        if date_column.strip().lower() == col.strip().lower():
            dataset[col] = pd.to_datetime(dataset[col], errors=errors)

            break
    else:
        raise KeyError(f"No {date_column} was found in the dataset")

    return dataset


# %%
convert_date(df).head()

# %%
column_profile(df, "Date")


# %%
def standardize_data(dataset: pd.DataFrame) -> pd.DataFrame:
    """
    Standardizes the datasets for analysis.

    Args:
        dataset (pd.DataFrame): DataFrame containing stock market data.

    Raises:
        TypeError: If the provided DataFrame is empty.
        EmptyDataError: If the provided dataset is empty

    Returns:
        pd.DataFrame : a organized dataframe for stock analysis and None upon failure
    """

    validate_dataframe(dataset)

    try:
        dataset["Ticker"] = dataset.iloc[0, 1]  # contains the ticker in row

        dataset["Date"] = dataset["Price"]  # making new columns named 'Date'

        dataset = dataset.drop(dataset.iloc[[0, 1]].index)  # dropping the top 2 rows

        dataset["Date"] = pd.to_datetime(dataset["Date"])  # converting to Datetime

        dataset = dataset.drop(columns="Price")  # price contains ticker and date

        dataset = dataset.reset_index(
            drop=True
        )  # resetting index of the dataset after dropping of the top 2 rows

        numerical_cols = dataset.columns.drop(
            ["Date", "Ticker"]
        )  # selecting columns excluding date and ticker which are stored as str

        for col in numerical_cols:
            dataset[col] = pd.to_numeric(
                dataset[col], errors="coerce"
            )  # converting columns to numeric from string

        return dataset

    except (ValueError, IndexError, TypeError) as e:
        print(f"Unexpected Error Occurred : {e}")
        raise


# %%
"""# takes in dataframe column to give max,min ,mean,mode of a column series
def column_profile(
dataset: pd.DataFrame,
columns_name: str
) -> dict:
Generates a dictionary containing metadata of the provided dataframe

Args:
dataset (pd.DataFrame): A pandas dataframe.
columns_name (str): specific column for inspection

Raises:
EmptyDataError: If the provided dataset is empty
TypeError : if the dataset is not dataframe
ValueError : if no given column is found in the dataset

Returns:
dict: a dictionary containing metadata.


validate_dataframe(dataset)

# check if the column exists
if columns_name not in dataset.columns:
raise ValueError(f'No such column was found "{columns_name}"')


column_summary = {}

# condition to make the function data type aware and perform specific calculations
if pd.api.types.is_numeric_dtype(
dataset[columns_name]
):  # numerical calculation on numeric dtype condition
column_summary = {
"Company Ticker": dataset["Ticker"].iat[
0
],  # for understanding which company dataset is being analyzed
"Name of column": dataset[columns_name].name,
"Size of column": dataset[
columns_name
].size,  # including missing values
"Data Type of column": dataset[
columns_name
].dtypes,  # returns data type of the column
"Missing values": dataset[columns_name]
.isna()
.sum(),  # returns missing values count
"Max value in column": dataset[columns_name].max(),  # returns max value
"Min value in the column": dataset[
columns_name
].min(),  # return minimum value
"Average": dataset[columns_name].mean(),  # return average value
"Mode of the column": dataset[columns_name]
.mode()
.iloc[
0
],  # kept the first mode (frequent) value , remove iloc to change to series ,
"Standard Deviation": dataset[columns_name].std(),
"Number of Unique Values": dataset[
columns_name
].nunique(),  # return number of unique values
"Total duplicates": dataset[columns_name]
.duplicated()
.sum(),  # total duplicate values
}

elif pd.api.types.is_datetime64_any_dtype(
dataset[columns_name]
):  # datetime calculation on date data type
column_summary = {
#'Company Ticker' : dataset['Ticker'].iat[0] , # for understanding which company dataset is being analyzed
"Name of column": dataset[columns_name].name,
"Size of column": dataset[
columns_name
].size,  # including missing values
"Data Type of column": dataset[
columns_name
].dtypes,  # returns data type of the column
"Missing values": dataset[columns_name]
.isna()
.sum(),  # returns missing values count
"Start date in the column": dataset[
columns_name
].min(),  # returns the start date
"End date in column": dataset[
columns_name
].max(),  # returns the end date
"Number of Unique dates": dataset[
columns_name
].nunique(),  # unique dates
"duplicate dates": dataset[columns_name]
.duplicated()
.sum(),  # total duplicate dates
}

# checking the number of weekdays and weekends in the date column 0-6 (where 5 and 6 are Saturday and Sunday)
weekend = dataset[columns_name].dt.day_of_week >= 5
column_summary["Weekends"] = weekend.sum()
column_summary["Weekdays"] = (~weekend).sum()

else:
column_summary = {
"Company Ticker": dataset["Ticker"].iat[
0
],  # for understanding which company dataset is being analyzed
"Name of column": dataset[columns_name].name,
"Size of column": dataset[
columns_name
].size,  # including missing values
"Data Type of column": dataset[
columns_name
].dtypes,  # returns data type of the column
"Missing values": dataset[columns_name]
.isna()
.sum(),  # returns missing values count
"Total duplicate dates": dataset[columns_name]
.duplicated()
.sum(),  # total duplicate dates
}

return column_summary"""


# %%
def get_missing_values(
    dataset: pd.DataFrame, converted_dataset: pd.DataFrame
) -> pd.DataFrame:
    """
    Generates a dataframe to verify if creation of missing value due to standardization(if any).

    Args:
            dataset (pd.DataFrame): A pandas dataframe .
            converted_dataset (pd.DataFrame): A pandas dataframe post-standardization.

    Raises:
            EmptyDataError: If the provided dataset is empty
            TypeError : If any of the args is not pandas dataframe
            ValueError : If duplicate columns are found in any dataset or either dataset is empty.Also raises error if any dataframe has unique columns

    Returns:
            pd.DataFrame: a dataframe showing the difference of missing values before and after

    """

    validate_dataframe(dataset)
    validate_dataframe(converted_dataset)

    # checking if both have valid columns structure
    if not dataset.columns.is_unique or not converted_dataset.columns.is_unique:
        raise ValueError("Duplicate columns were detected")

    # checking if columns in dataframes are different than expected
    if set(dataset.columns) != set(converted_dataset.columns):
        raise ValueError("Both dataframes must have same columns")

    combined_dataset = None

    initial_missing = pd.Series(
        dataset.isna().sum()
    )  # series which returns missing values before conversion

    final_missing = pd.Series(
        converted_dataset.isna().sum()
    )  # series which returns missing values before conversion

    combined_dataset = pd.concat([initial_missing, final_missing], axis=1)

    combined_dataset.columns = [
        "Before_Conversion",
        "After_Conversion",
    ]  # naming columns

    combined_dataset["Difference"] = (
        combined_dataset["After_Conversion"]
        - combined_dataset["Before_Conversion"]  # vectorization
    )  # calculating missing difference

    return combined_dataset


# %%
get_missing_values(df, df)  # same df to check behavior


# %%
def structure_validation(
    dataset: pd.DataFrame,
    date_column: str = "Date",
    open: str = "Open",
    high: str = "High",
    low: str = "Low",
    close: str = "Close",
    volume: str = "Volume",
    ticker: str = "Ticker",
) -> dict:
    """
    Dataset validation can be used to check if the dataset provided "pass" for EDA.
    OHLCV dataset including custom date and ticker column can be provided as args

    Args:
            dataset (pd.DataFrame): A pandas dataframe of OHLCV dataset including "Date" & "Ticker".

    Raises:
            EmptyDataError: If the provided dataset is empty
            TypeError : If any of the args is not pandas dataframe
            MissingColumnsError: raises if the custom date column is missing.Defaults to "Date"

    Returns:
            dict: returns a dictionary containing values as "Pass" or failed with relevant information

    """
    validate_dataframe(dataset)

    structure_summary = {}

    column_avail_check(dataset, column_name=date_column)

    column_avail_check(dataset, column_name=open)

    column_avail_check(dataset, column_name=high)

    column_avail_check(dataset, column_name=low)

    column_avail_check(dataset, column_name=close)

    column_avail_check(dataset, column_name=volume)

    column_avail_check(dataset, column_name=ticker)

    req_cols = {close, high, low, open, volume, ticker, date_column}
    missing_cols = req_cols - set(dataset.columns)

    # missing columns check
    structure_summary["Missing Columns"] = (
        f"Failed! Missing Column(s): {missing_cols}" if missing_cols else "Passed"
    )

    # date column check
    structure_summary["Date Column Check"] = (
        f"Failed! The {date_column} provided is not converted to or in pandas datetime format"
        if not pd.api.types.is_datetime64_any_dtype(dataset[date_column])
        else "Passed"
    )

    # numeric data type validation (Allows both float and int types)
    numeric_cols = [open, high, low, close, volume]
    not_numeric_cols = [
        col for col in numeric_cols if pd.api.types.is_numeric_dtype(dataset[col])
    ]

    structure_summary["Numeric Dtype Check"] = (
        f"Failed! Non-Numeric Column(s):{not_numeric_cols}"
        if not not_numeric_cols
        else "Passed"
    )

    # ticker(string) validation
    structure_summary["Ticker Dtype Check"] = (
        "Passed"
        if pd.api.types.is_string_dtype(dataset[ticker])
        else f"Failed! Ticker dtype is: {dataset[ticker].dtype}"
    )
    return structure_summary


# %%
structure_validation(df)


# %%
def validate_dates(dataset: pd.DataFrame, date_column: str = "Date") -> dict:
    """
    Generates a dictionary on validation of dates column.

    Args:
            dataset (pd.DataFrame): A pandas dataframe.
            date_column (str,Optional): a custom column containing dates in provided dataset.Defaults to "Date"

    Raises:
            EmptyDataError: If the provided dataset is empty
            TypeError : If any of the args is not pandas dataframe
    Returns:
            dict: A dictionary containing metadata of the custom dates column.returns empty dict if the column is not pandas datetime.

    """
    validate_dataframe(dataset)

    column_summary = {}

    if pd.api.types.is_datetime64_any_dtype(dataset[date_column]):
        column_summary = {
            "column_name": date_column,
            "missing_date": dataset[date_column].isna().sum(),
            # checking whether your dates are arranged from oldest to newest.
            "is_in_ascending": dataset[
                date_column
            ].is_monotonic_increasing,  # arranged in oldest to newest
            "is_in_descending": dataset[
                date_column
            ].is_monotonic_decreasing,  # arranged in oldest to newest
            "start_date": dataset[date_column].min(),
            "end_date": dataset[date_column].max(),
            "minimum_days_gap": dataset[date_column].sort_values().diff().min(),
            "max_days_gap": dataset[date_column].sort_values().diff().max(),
            "contains_future": (
                dataset[date_column] > pd.Timestamp.today()
            ).sum(),  # returns number of future dates
            "unique_dates": dataset[date_column].nunique(),
            "duplicate_date": dataset[date_column].duplicated().sum(),
        }

    return column_summary


# %%
validate_dates(df)

# %%
validate_dates(df, "High")


# %%
def validate_float_point(point: int) -> bool:
    """A helper function to validate float point arg

    Args:
        point (int): an integer

    Raises:
        TypeError: raise if bool (subclass of int) or not an integer is provided
        ValueError: if the point arg is negative

    Returns:
        bool: returns true if passes exceptions else raises them
    """

    if isinstance(point, bool) or not isinstance(point, int):
        raise TypeError(
            f"Invalid type for float_points: expected int ,got {type(point).__name__}). "
        )

    if point < 0:
        raise ValueError(f"The float_point arg cannot be negative, got {point}")

    return True


# %%
def check_monotonic(dataset: pd.DataFrame, date_column: str = "Date") -> bool:
    """Checks if the target date column is monotonic or not. Converts the the target column to pandas datetime format.

    Args:
        dataset (pd.DataFrame): a pandas OHLCV dataframe with date column must be datetime format
        date_column (str): the target column to be checked. this function modifies the provided column to pandas datetime and checks is monotonic or not.

    Raises:
        EmptyDataError: raised when dataset is empty by function "validate_dataframe"
        KeyError: raises error if the date column is not present in the dataset

    Returns:
        bool: True if monotonic increasing else returns False
    """

    validate_dataframe(dataset)

    convert_date(dataset, date_column=date_column)  # converts to pandas datetime

    for index, col in enumerate(dataset.columns.str.strip().str.lower()):
        if date_column.strip().lower() == col:
            if pd.api.types.is_datetime64_any_dtype(
                dataset.iloc[:, index]
            ):  # column position
                is_increasing = dataset.iloc[:, index].is_monotonic_increasing

                # is_decreasing = dataset.iloc[:,index].is_monotonic_decreasing (commented due to designing problem)

                return is_increasing

    return False


# %%
def column_check(
    dataset: pd.DataFrame,
    open: str = "Open",
    high: str = "High",
    low: str = "Low",
    close: str = "Close",
    volume: str = "Volume",
    ticker: str = "Ticker",
    date_column: str = "Date",
) -> bool:
    """Checks required (OHLCV including "Date" and "Ticker")columns availability. Updated with custom names which can be provided.

    Defaults to "Open", "High","Low","Close","Volume","Ticker" and "Date" respectively

    Args:
        dataset (pd.DataFrame): A pandas dataframe

    Returns:
        bool: returns True for "OHLCV" including "Date" & 'Ticker' is available else False
    """

    validate_dataframe(dataset)

    req_col = [open, high, low, close, volume, ticker, date_column]

    clean_req = []

    for col in req_col:
        clean_req.append(col.strip().lower())

    actual_col = [col for col in dataset.columns]

    clean_actual = []

    for col in actual_col:
        clean_actual.append(col.strip().lower())

    required = set(clean_req)
    actual = set(clean_actual)

    if required.issubset(actual):
        return True

    return False


# %%
def duplicate_date_check(dataset: pd.DataFrame, date_column: str = "Date"):
    """Check and raises error if duplicate dates are found

    Args:
        dataset (pd.DataFrame): a pandas dataframe

    Raises:
        ValueError: raises if duplicate dates are found
    """
    if dataset[date_column].duplicated().any():  # (updated)
        raise ValueError(f"Duplicate dates found in column: {date_column}")


# %%
def validate_period(period: int | list[int]) -> list[int]:
    """A helper function that validates "period" input.

    Args:
        period (int | list[int]): an integer value or a list containing integers

    Raises:
        TypeError: if not list or int.
        TypeError: if invalid arg is provided.
        ValueError: period must be greater than 0

    Returns:
        list[int]: validated and normalized list of periods
    """

    # convert int to list
    if isinstance(period, int):
        period = [period]

    # checking values inside list
    for p in period:
        if isinstance(p, bool) or not isinstance(p, int):
            raise TypeError(
                f"Invalid arg for period! expected int or list[int], got {type(p).__name__}"
            )

        if p <= 0:
            raise ValueError("Period must be greater than zero")

    return period


# %%
def make_monotonic_increasing(
    dataset: pd.DataFrame, date_column: str = "Date"
) -> pd.DataFrame:
    """A helper function to change if not monotonic increasing

    Args:
        dataset (pd.DataFrame): a pandas OHLCV dataframe containing 'Date' column.
        date_column (str): the column which contains dates in the dataset

    Returns:
        pd.DataFrame: a pandas OHLCV dataframe with converted monotonically increasing 'Date' column
    """
    return (dataset := dataset.sort_values(by=date_column, ascending=True))


# %%
def save_processed(dataset: pd.DataFrame) -> bool:
    """Saves the given dataset in the 'processed' folder.(updated with pathlib)

    Args:
            dataset (pd.DataFrame): A pandas dataframe .

    Raises:
            EmptyDataError: If the provided dataset is empty
            TypeError : If any of the args is not pandas dataframe
    Returns:
            dict: A dictionary containing metadata of the 'Dates' column

    """
    validate_dataframe(dataset)

    # folder path
    folder_path = Path(PROCESSED_PATH) / "yahoo_finance"

    # creating directory (updated with pathlib)
    folder_path.mkdir(parents=True, exist_ok=True)

    # obtain the ticker name from dataset
    ticker = dataset["Ticker"].iloc[0]

    # name the file with with ticker in prefix
    filename = f"{ticker}.csv"

    # join the path (updated with pathlib)
    save_file = folder_path / filename

    dataset.to_csv(save_file, mode="x", index=False)

    print(f"The file {filename} has been saved!")

    return True


# %%
def pipeline() -> str:
    """
    A pipeline that saves the dataset upon success

    Returns:
        str: details on how many files were saved
    """

    logging.info("Starting Pipeline")

    access_list = list(SECTOR_WISE_PATH.glob("*.csv"))

    saved_file_count = 0

    if not access_list:
        logging.error("The folder contains no csv files")

    logging.info("Accessing each dataset in the folder named 'yahoo_finance'")

    for i in range(len(access_list)):
        try:
            df = pd.read_csv(access_list[i])

        except Exception as e:
            logging.error(f"Unable to access dataset: {e}")

        else:
            logging.info("Standardizing dataset and assigning a new variable")
            df_stand = standardize_data(df)

            if df_stand is None:
                logging.warning("Failed to standardized the dataset")

            if df_stand is not None:
                logging.info("Validating Structure")

                temp = structure_validation(df_stand)

                if temp:
                    logging.info("Saving dataset!")
                    save_processed(df_stand)
                    saved_file_count += 1

                else:
                    logging.error("Structure Validation has failed")

    return f"Saved {saved_file_count} in the processed folder out of {len(access_list)}"


# %%
# pipeline()

# %%
# removed as it can cause unexpected mutation/changes to the dataset
"""def round_float(
dataset: pd.DataFrame,
r: int = 2 # default value
) -> pd.DataFrame:
Round floating-point columns in a Pandas DataFrame.

Rounds all floating-point columns to the specified decimal
precision. The default precision is 2 decimal places.

Args:
dataset (pd.DataFrame): The DataFrame to be modified.
r (int): Number of decimal places to retain. Defaults to 2.

Raises:
TypeError: If dataset is not a DataFrame or r is not an integer.
ValueError: If r is negative.
EmptyDataError: If the provided DataFrame is empty.

Returns:
pd.DataFrame: The modified DataFrame with rounded float columns.
validate_dataframe(dataset)

validate_float_point(r) #updated

for col in dataset.columns:
if pd.api.types.is_float_dtype(dataset[col]):
dataset[col] = round(dataset[col], r)

return dataset"""
