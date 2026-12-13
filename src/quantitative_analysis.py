# %%
import sys

sys.path.append("../src")
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
from data_validation import (
    validate_dataframe,
    check_monotonic,
    column_avail_check,
    get_dataset,
    convert_date,
    duplicate_date_check,
    validate_float_point,
    make_monotonic_increasing,
    validate_period,
)

# %%
PROJECT_ROOT = Path.cwd().parent

first_20_path: Path = (
    PROJECT_ROOT / "data" / "processed" / "yahoo_finance" / "first_20_companies"
)

# %%
df = get_dataset(first_20_path, 0)


# %%
def calculate_moving_average(
    dataset: pd.DataFrame,
    period: (
        list[int] | int | None
    ) = None,  # defaults to none due to risk of unexpected changes to the list(Mutable Default Argument Behavior)
    date_column: str = "Date",
) -> pd.DataFrame:
    """Calculates Moving Averages from Short to Long Term Trends (MA20,MA50,MA200) and appends to existing dataframe.

    Args:
        dataset (pd.DataFrame): a pandas dataframe
        period (int | list[int] | None): A single moving-average period or a list of periods.
                Defaults to [20, 50, 200] when None is provided. Removes duplicates if list is provided.
        date_column (str,Optional): the column containing dates.Defaults to 'Date'

    Raises:
        ValueError: raises if period is negative or 0.
        validate_dataframe (function): raises errors if dataset is empty or not a pandas dataframe
        TypeError: raises if Period is not an integer or a list containing integers.

    Returns:
        pd.DataFrame: a pandas dataframe of OHLCV including moving averages of given period.
                        if empty list is provided it simply returns the dataframe unchanged
    """

    validate_dataframe(dataset)

    convert_date(dataset, date_column=date_column)  # default error = 'coerce'

    # important checks before rolling average
    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(
            dataset, date_column=date_column
        ).reset_index(drop=True)

    # duplicate check
    duplicate_date_check(dataset, date_column=date_column)

    # default list for period arg
    if period is None:
        period = [20, 50, 200]

    # validates period
    period = validate_period(period)

    period = list(dict.fromkeys(period))

    for i in period:
        dataset[f"MA{i}"] = dataset["Close"].rolling(window=i).mean()

    return dataset


# %%
calculate_moving_average(df).head()

# %%
(calculate_moving_average(df).head())

# %%
convert_date(df).head()


# %%
def correlation_matrix(
    dataset: pd.DataFrame,
    date_column: str = "Date",
    open_column: str = "Open",
    high_column: str = "High",
    low_column: str = "Low",
    close_column: str = "Close",
    volume_column: str = "Volume",
) -> pd.DataFrame:
    """Helper function which creates dataframe helps to create heatmap graph

    Args:
        dataset (pd.DataFrame): a pandas dataset containing OHLCV stock data
        date_column (str, optional): a column containing dates of the stock dataset provided. Defaults to 'Date'.
        open_column (str, optional): a column containing Open values of the stock dataset provided. Defaults to 'Open'.
        high_column (str, optional): a column containing high values of the stock dataset provided. Defaults to 'High'.
        low_column (str, optional): a column containing low values of the stock dataset provided. Defaults to 'Low'.
        close_column (str, optional): a column containing closing price values of the stock dataset provided. Defaults to "Close".
        volume_column (str, optional): a column containing trading volume of the stock dataset provided. Defaults to 'Volume'.

    Raises:
        MissingColumnsError: raises error if any column is missing

    Returns:
        pd.DataFrame: a pandas dataframe of correlation matrix of the provided dataset
    """

    # checks and raises errors (refer above functions)
    # validate_dataframe(dataset)
    # updated column checks with helper function
    column_avail_check(dataset, column_name=date_column)

    column_avail_check(dataset, column_name=open_column)

    column_avail_check(dataset, column_name=high_column)

    column_avail_check(dataset, column_name=low_column)

    column_avail_check(dataset, column_name=close_column)

    column_avail_check(dataset, column_name=volume_column)

    convert_date(dataset, date_column=date_column)

    duplicate_date_check(dataset, date_column=date_column)

    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(
            dataset, date_column=date_column
        ).reset_index(drop=True)

    corr = dataset[
        [open_column, high_column, low_column, close_column, volume_column]
    ].corr()

    return corr


# %%
round(correlation_matrix(df), 3)


# %%
def calculate_adv(  #
    dataset: pd.DataFrame,
    period: list[int] | int | None = None,
    date_column: str = "Date",
) -> pd.DataFrame:
    """Calculates Average Daily Volume over a specified rolling window (might contain missing values depending on period).

    Args:
        dataset (pd.DataFrame): a pandas dataframe
        period (int): int or list[int] type. default at '1'. updated and a list can be provided containing integers.
        date_columns (Optional , str): the column containing date.Default to 'Date'

    Raises:
        ValueError: period is less than or equal to zero, or dates are not monotonically increasing.
        validate_dataframe (function): raises errors if dataset is empty or not a pandas dataframe
        TypeError: period is Boolean or not an integer.

    Returns:
        pd.DataFrame: a pandas dataframe
    """

    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=date_column)

    convert_date(dataset, date_column=date_column)  # default error = 'coerce'

    # important checks before daily average
    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(
            dataset, date_column=date_column
        ).reset_index(drop=True)

    # duplicate check
    duplicate_date_check(dataset, date_column=date_column)

    if period is None:
        period = [20, 50, 200]

    period = validate_period(period)

    period = list(dict.fromkeys(period))

    for i in period:
        dataset[f"ADV{i}"] = dataset["Volume"].rolling(window=i).mean()

    return dataset


# %%
calculate_adv(df).head()


# %%
def volume_spike(
    dataset: pd.DataFrame,
    avg_daily_volume: str = "ADV20",
    volume_column: str = "Volume",
    date_column: str = "Date",
) -> pd.DataFrame:
    """Produces a dataset with Volume Spike. To calculate,the dataset provided must have calculated average daily volume

    Args:
        dataset (pd.DataFrame): a pandas data frame of OHLCV stock data.
        avg_daily_volume (str): the name of column containing 'average daily volume' in the dataset.Defaults to 'ADV20'(20 day rolling average daily volume)
        volume_column (str): the name of column containing the volume data of the stock dataset provided.Defaults to 'Volume'
        date_column (str): the column containing date.Default to "Date"

    Raises:
        validate_dataframe (function): raises errors if dataset is empty or not a pandas dataframe
        MissingColumnsError: raises if Volume or average daily volume column is missing from dataset provided

    Returns:
        _type_: a pandas dataframe
    """
    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=date_column)

    column_avail_check(dataset, column_name=avg_daily_volume)

    column_avail_check(dataset, column_name=volume_column)

    convert_date(dataset, date_column=date_column)

    duplicate_date_check(dataset, date_column=date_column)

    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(
            dataset, date_column=date_column
        ).reset_index(drop=True)

    # volume_df = dataset[[volume_column, avg_daily_volume]].where(dataset[volume_column] > (2 * dataset[avg_daily_volume]), np.nan).dropna() # can be used in returned if only to view the dataframe

    dataset["Volume_Spike"] = dataset[volume_column].where(
        dataset[volume_column] > (2 * dataset[avg_daily_volume]), np.nan
    )

    return dataset


# %%
volume_spike(df).tail()


# %%
def rvol(
    dataset: pd.DataFrame,
    adv_column: str = "ADV20",
    volume_column: str = "Volume",
    date_column: str = "Date",
) -> pd.DataFrame:
    """Appends Relative Volume Analysis on the provided dataframe.

    Args:
        dataset (pd.DataFrame): pandas dataframe
        adv_column (str): target column containing "average daily volume".Default is "20 day rolling average daily volume"
        volume_column (str): the target column containing "Volume" of the stock data.
        date_column (str,Optional): the column containing dates. Default to "Date"

    Raises:
        validate_dataframe (function): raises errors if dataset is empty or not a pandas dataframe
        MissingColumnsError: raises if custom Volume , average daily volume or date column is missing from dataset provided.Defaults to "ADV20","Volume" and "Date" respectively

    Returns:
        pd.DataFrame: pandas dataframe appended with "Relative Volume Analysis"
    """
    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=date_column)

    convert_date(dataset, date_column=date_column)

    duplicate_date_check(dataset, date_column=date_column)

    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(
            dataset, date_column=date_column
        ).reset_index(drop=True)

    column_avail_check(dataset, column_name=adv_column)

    column_avail_check(dataset, column_name=volume_column)

    adv = dataset[adv_column]
    valid_adv = np.isfinite(adv) & (adv > 0)  # validates the adv column

    dataset["RVOL"] = dataset[volume_column] / adv.where(valid_adv)

    return dataset


# %%
def calculate_returns(
    dataset: pd.DataFrame, date_column: str = "Date", close_column: str = "Close"
) -> pd.DataFrame:
    """Calculates Percentage of Returns (daily , monthly and yearly) of the stock dataset and appends the column.

    Args:
        dataset (pd.DataFrame): [description]
        date_column (str, optional): [description]. Defaults to 'Date'.
        close_column (str, optional): [description]. Defaults to "Close".

    Raises:
        EmptyDataError (function): raises errors if dataset is empty or not a pandas dataframe
        MissingColumnsError: raises if custom close & date column is missing from dataset provided.Defaults to "Date","Close" respectively

    Returns:
        pd.DataFrame: stock dataset with Daily , Monthly and Yearly Return percentage appended on provided dataset.
    """
    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=date_column)

    column_avail_check(dataset, column_name=close_column)

    convert_date(dataset, date_column=date_column)

    duplicate_date_check(dataset, date_column=date_column)

    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(
            dataset, date_column=date_column
        ).reset_index(drop=True)

    dataset["Daily_Return"] = dataset[close_column].pct_change(fill_method=None) * 100

    # monthly return
    monthly_df = dataset.resample("ME", on=date_column)[[close_column]].last()

    monthly_returns = monthly_df[close_column].pct_change(fill_method=None) * 100

    monthly_dates = dataset.groupby(dataset[date_column].dt.to_period("M"))[
        date_column
    ].max()

    monthly_return_map = pd.Series(monthly_returns.values, index=monthly_dates.values)

    dataset["Monthly Return"] = dataset[date_column].map(monthly_return_map)

    # yearly return
    yearly_df = dataset.resample("YE", on=date_column)[[close_column]].last()

    yearly_returns = yearly_df[close_column].pct_change(fill_method=None) * 100

    yearly_dates = dataset.groupby(dataset[date_column].dt.to_period("Y"))[
        date_column
    ].max()

    yearly_return_map = pd.Series(yearly_returns.values, index=yearly_dates.values)

    dataset["Yearly Return"] = dataset[date_column].map(yearly_return_map)

    return dataset


# %%
calculate_returns(df).head()

# %%
df.loc[:, ["Date", "Close", "Daily_Return", "Monthly Return", "Yearly Return"]].head()


# %%
def up_days(
    dataset: pd.DataFrame, daily_return_column: str = "Daily_Return"
) -> pd.DataFrame:
    """A helper function that produces 'Up Days' dataframe (Close_t > Close_t-1). The dataframe must contain calculated "Daily returns"

    Args:
        dataset (pd.DataFrame): a pandas OHLCV dataframe
        daily_return_column (str): target column with calculated 'Daily Return'. Default is "Daily_Return"

    Raises:
        ValueError: Raises error is the "Daily_Return" column is not found
        MissingColumnsError: raises if no calculated no custom daily returns is available.Defaults to "Daily_Return"

    Returns:
        pd.DataFrame: returns dataframe contain Up Days
    """

    # validation function for dataset
    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=daily_return_column)

    return dataset[dataset[daily_return_column] > 0]


# %%
up_days(df).head()


# %%
def down_days(
    dataset: pd.DataFrame, daily_return_column: str = "Daily_Return"
) -> pd.DataFrame:
    """A helper function that produces 'Down Days' dataframe (Close_t < Close_t-1).The dataframe must contain calculated "Daily returns"

    Args:
        dataset (pd.DataFrame): a pandas OHLCV dataframe
        daily_return_column (str): target column with calculated 'Daily Return'. Default is "Daily_Return"

    Raises:
        ValueError: Raises error is the "Daily_Return" column is not found
        MissingColumnsError: raises if custom daily return column is not provided. Defaults to "Daily_Return"

    Returns:
        pd.DataFrame: returns dataframe contain Down Days
    """

    # validation function for dataset
    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=daily_return_column)

    return dataset[dataset[daily_return_column] < 0]


# %%
down_days(df).head()


# %%
def avg_up_volume(
    dataset: pd.DataFrame, float_points: int = 2, volume_col: str = "Volume"
) -> int | float:
    """A helper function to calculate average/mean of "Up Days Volume"

    Uses 'Volume' or the column which consists the volume traded of the dataset

    Args:
        dataset (pd.DataFrame): a pandas OHLCV dataset
        float_points (int, optional): required decimal/float points. Defaults to 2.
        volume_col (str): the "Volume" column of dataset which shall be used for calculation.Default is "Volume"

    Returns:
        float : returns average/mean of "Up Days"
    """
    # validates if dataset is empty or pandas dataframe
    validate_dataframe(dataset)

    validate_float_point(float_points)

    return round(up_days(dataset)[volume_col].mean(), float_points)


# %%
def avg_down_volume(
    dataset: pd.DataFrame, float_points: int = 2, volume_col: str = "Volume"
) -> int | float:
    """A helper function to calculate average/mean of "Down Days Volume" and rounds them to arg provided.

    Uses 'Volume' or the column which consists the volume traded of the dataset

    Args:
        dataset (pd.DataFrame): a pandas OHLCV dataset
        float_points (int, optional): required decimal/float points. Defaults to 2.
        volume_col (str): the "Volume" column of dataset which shall be used for calculation.Default is "Volume"

    Returns:
        float: returns average/mean of "Down Days"
    """
    # validates if dataset is empty or pandas dataframe
    validate_dataframe(dataset)

    validate_float_point(float_points)

    return round(down_days(dataset)[volume_col].mean(), float_points)


# %%
up_days(df).head()

# %%
down_days(df).head()

# %%
avg_up_volume(df, 5)

# %%
avg_down_volume(df, 5)


# %%
def cumulative_return(
    dataset: pd.DataFrame,
    float_point: int = 2,
    close_column: str = "Close",
    date_column: str = "Date",
) -> int | float:
    """Calculates and returns the cumulative return value

    Args:
        dataset (pd.DataFrame): a pandas OHLCV dataframe
        float_point (int, optional): round of value for floating point number. Defaults to 2.
        close_column (str): a column consisting of closing price of the stock dataset.Defaults to "Close"
        date_column (str, Optional): a column containing date period of the dataset.Defaults to 'Date'

    Raises:
        ValueError: 'Close' is not in columns of provided dataset
        TypeError: if float is not an integer
        ValueError: raises if 'start_value' is 0 and 'start_value' is negative
        MissingColumnError: raises if custom date or close price column name is not provided. Defaults to "Date" , "Close" respectively

    Returns:
        int | float: returns cumulative return of the provided dataset can be a float or int
    """
    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=date_column)

    convert_date(dataset, date_column=date_column)

    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(
            dataset, date_column=date_column
        ).reset_index(drop=True)

    duplicate_date_check(dataset, date_column=date_column)

    column_avail_check(dataset, column_name=close_column)

    validate_float_point(float_point)

    start_value = dataset[close_column].iloc[0]

    if not np.isfinite(start_value) or start_value <= 0:
        raise ValueError(f"Invalid Starting Value, got {start_value}")

    end_value = dataset[close_column].iloc[-1]

    if not np.isfinite(end_value) or end_value <= 0:
        raise ValueError(f"Invalid Ending Value, got {end_value}")

    return round((((end_value / start_value) - 1) * 100), float_point)


# %%
cumulative_return(df)


# %%
def mean_daily_return(
    dataset: pd.DataFrame,
    float_point: int = 2,
    daily_return_columns: str = "Daily_Return",
) -> int | float:
    """Calculates and return 'Mean Daily Return'

    Args:
        dataset (pd.DataFrame): a pandas OHLCV dataset
        float_point (int, optional): round of value for floating point number. Defaults to 2.
        daily_return_columns (str): the daily return column which is calculated.Default to "Daily_Return"

    Raises:
        MissingColumnsError: 'Daily_Return' is not in columns of provided dataset
        TypeError: if float is not an integer
        ValueError: if float_point is negative

    Returns:
        int | float: returns the mean daily return of the dataframe of stock data
    """
    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=daily_return_columns)

    validate_float_point(float_point)

    return round(dataset[daily_return_columns].mean(), float_point)


# %%
mean_daily_return(df)


# %%
def calculate_moving_std(
    dataset: pd.DataFrame,
    period: int | list[int] | None = None,
    date_column: str = "Date",
    daily_return_column: str = "Daily_Return",
) -> pd.DataFrame:
    """Calculates Moving Standard Deviation. defaults to (SD20,SD50,SD200) and appends to existing dataframe. Must be ran after adding "Daily Returns"

    Args:
        dataset (pd.DataFrame): a pandas dataframe of stock OHLCV
        period (int | list[int] | None): time period to be calculated.Default is a [20,50,200].
        date_column (str): the column name which contains "time period" or trading "dates" in the stock dataset.Defaults to "Date"
        daily_return_column (str): the column which contains calculated daily return of the stock dataset.Defaults to "Daily_Return"

    Raises:
        ValueError: raises if dataset if not monotonically increasing
        validate_dataframe (function): raises errors if dataset is empty or not a pandas dataframe
        MissingColumnsError: if no custom column name for daily returns, date is provided.Defaults to "Daily_Return" and "Date" respectively.

    Returns:
        pd.DataFrame: a pandas dataframe with appended with rolling SD's
    """
    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=daily_return_column)

    column_avail_check(dataset, column_name=date_column)

    convert_date(dataset, date_column=date_column)  # default error = 'coerce'

    # important checks before rolling average
    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(
            dataset, date_column=date_column
        ).reset_index(drop=True)

    # duplicate check
    duplicate_date_check(dataset, date_column=date_column)

    if period is None:
        period = [20, 50, 200]  # default period

    period = validate_period(period)

    period = list(dict.fromkeys(period))

    for per in period:
        dataset[f"SD{per}"] = dataset[daily_return_column].rolling(window=per).std()

    return dataset


# %%
(calculate_moving_std(df)).head()


# %%
def log_returns(
    dataset: pd.DataFrame, date_column: str = "Date", close_column: str = "Close"
) -> pd.DataFrame:
    """Calculates Log Returns (daily , monthly and yearly) of the stock dataset and appends the column

    Args:
        dataset (pd.DataFrame): pandas dataframe of stock OHLCV
        close_column (str): the column name which contains closing price of stock dataset.Default to 'Close'
        date_column (str): the column name which contains "dates" of the dataset.Defaults to "Date"

    Raises:
        validate_dataframe (function): raises errors if dataset is empty or not a pandas dataframe
        MissingColumnsError: raises if custom column name for Closing price trade or date column is not provided.Defaults to "Date","Close" respectively

    Returns:
        pd.DataFrame: pandas dataframe with log returns appended on the dataset
    """
    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=date_column)

    column_avail_check(dataset, column_name=close_column)

    convert_date(dataset, date_column=date_column)

    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(
            dataset, date_column=date_column
        ).reset_index(drop=True)

    duplicate_date_check(
        dataset, date_column=date_column
    )  # must not contain duplicate dates else raises error

    # updated
    current_price = dataset[close_column]
    previous_price = current_price.shift(1)

    valid_prices = (
        np.isfinite(current_price)
        & (current_price > 0)
        & np.isfinite(previous_price)
        & (previous_price > 0)
    )

    # logarithm of the ratio of consecutive closing prices
    daily_log_return = np.log(current_price / previous_price)

    dataset["Daily Log Return"] = pd.Series(
        daily_log_return, index=dataset.index
    ).where(valid_prices)

    # ............................monthly return...............................

    monthly_df = dataset.resample("ME", on=date_column)[[close_column]].last()

    current_price = monthly_df[close_column]
    previous_price = current_price.shift(1)

    valid_prices = (
        np.isfinite(current_price)
        & (current_price > 0)
        & np.isfinite(previous_price)
        & (previous_price > 0)
    )

    monthly_returns = pd.Series(
        np.log(current_price / previous_price), index=monthly_df.index
    ).where(valid_prices)

    monthly_dates = dataset.groupby(dataset[date_column].dt.to_period("M"))[
        date_column
    ].max()

    monthly_return_map = pd.Series(
        np.asarray(monthly_returns), index=monthly_dates.values
    )

    dataset["Monthly Log Return"] = dataset[date_column].map(monthly_return_map)

    # .............................yearly return...............................

    yearly_df = dataset.resample("YE", on=date_column)[[close_column]].last()

    current_price = yearly_df[close_column]
    previous_price = current_price.shift(1)

    valid_prices = (
        np.isfinite(current_price)
        & (current_price > 0)
        & np.isfinite(previous_price)
        & (previous_price > 0)
    )

    yearly_returns = pd.Series(
        np.log(current_price / previous_price), index=yearly_df.index
    ).where(valid_prices)

    yearly_dates = dataset.groupby(dataset[date_column].dt.to_period("Y"))[
        date_column
    ].max()

    yearly_return_map = pd.Series(np.asarray(yearly_returns), index=yearly_dates.values)

    dataset["Yearly Log Return"] = dataset[date_column].map(yearly_return_map)

    return dataset


# %%
log_returns(df).head().tail()


# %%
def daily_cumulative_return(
    dataset: pd.DataFrame, close_column: str = "Close", date_column: str = "Date"
) -> pd.DataFrame:
    """Calculates "daily" cumulative returns. Cumulative returns will preserve NaN value if missing values are found in "Close"

    Raises:
        MissingColumnsError: raises error if a custom column of closing price and date is not provided.Defaults to "Close" and 'Date"
        ValueError: if the Starting value of "Close" is infinite,-infinite or 'nan'
        ValueError: Starting Value of the 'Close' column must be greater than 0

    Returns:
        pd.DataFrame : a pandas dataframe with appended "Cumulative_Return" calculated column
    """

    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=date_column)

    convert_date(dataset, date_column=date_column)

    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(
            dataset, date_column=date_column
        ).reset_index(drop=True)

    duplicate_date_check(dataset, date_column=date_column)

    column_avail_check(dataset, column_name=close_column)

    if not np.isfinite(dataset[close_column]).all():
        warnings.warn(
            "Missing values detected in Close. Cumulative returns will preserve NaN values."
        )

    start_value = dataset[close_column].iloc[0]

    if not np.isfinite(start_value):
        raise ValueError(f"start_value must be finite, got {start_value}")

    if start_value <= 0:
        raise ValueError(f"Value must be positive/valid : {start_value}")

    dataset["Cumulative_Return"] = (
        dataset[close_column] / start_value
    ) - 1  # vectorization

    return dataset


# %%
(daily_cumulative_return(df).head())


# %%
def cagr(
    dataset: pd.DataFrame, close_column: str = "Close", date_column: str = "Date"
) -> float:
    """Calculates Compound Annual Growth Rate(CAGR) using "Close" values arranged in monotonically increasing order.

    Args:
        dataset (pd.DataFrame): a pandas dataframe of OHLCV stock.
        close_column (str):
        date_column (str):

    Raises:
        MissingColumnsError: raises if custom column name for closing price or date column is missing.Defaults to "Close" and "Date" respectively
        TypeError: raises if period arg is invalid
        ValueError: if period ,starting value or ending value are less than or equal 0
        ValueError: if start value or end value is not finite numbers

    Returns:
        float:  returns the Compound Annual Growth of the dataset using "Close"
    """
    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=date_column)

    convert_date(dataset, date_column=date_column)

    duplicate_date_check(dataset, date_column=date_column)

    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(
            dataset, date_column=date_column
        ).reset_index(drop=True)

    column_avail_check(dataset, column_name=close_column)

    end_date = dataset[date_column].max()

    start_date = dataset[date_column].min()

    period = (
        end_date - start_date
    ).days / 365.25  # 365.25 because the date column may contain leap year

    if not np.isfinite(period) or period <= 0:
        raise ValueError(f"Period must be positive and finite, got {period}")

    start_value = dataset[close_column].iloc[0]

    end_value = dataset[close_column].iloc[-1]

    # checks for if the value is nan , +inf or -inf
    if not np.isfinite(start_value):
        raise ValueError(f"start value must be finite, got {type(start_value)}")

    if start_value <= 0:
        raise ValueError(f"Start Value must be positive/valid : {start_value}")

    if not np.isfinite(end_value):
        raise ValueError(f"end value must be finite, got {type(end_value)}")

    if end_value <= 0:
        raise ValueError(f"End Value must be positive/valid : {end_value}")

    return np.power((end_value / start_value), 1 / period) - 1


# %%
cagr(df) * 100


# %%
def volatility(
    dataset: pd.DataFrame, date_column: str = "Date", close_column: str = "Close"
) -> float:
    """Calculates daily volatility of daily returns

    Args:
        dataset: A pandas DataFrame containing stock data.
        close_column: Name of the column containing closing prices.Defaults to "Close"

    Raises:
        MissingColumnsError: raises if custom column name for closing price or date is missing.Defaults to "Close" or "Date" respectively

    Returns:
        float: volatility float value of the daily returns
    """
    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=date_column)

    convert_date(dataset, date_column=date_column)

    duplicate_date_check(dataset, date_column=date_column)

    column_avail_check(dataset, column_name=close_column)

    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(
            dataset, date_column=date_column
        ).reset_index(drop=True)

    returns = dataset[close_column].pct_change(fill_method=None)

    volatility = returns.std()

    return volatility


# %%
volatility(df)

# %%
df.head()


# %%
def calculate_rolling_volatility(
    dataset: pd.DataFrame,
    date_column: str = "Date",
    close_column: str = "Close",
    period: int | list[int] | None = None,
) -> pd.DataFrame:
    """Calculates rolling volatility of the OHLCV stock dataset provided with respect to period

    Args:
        dataset (pd.DataFrame): a pandas OHLCV dataframe with Daily Returns calculated
        date_column (str, optional): a custom column name containing date. Defaults to 'Date'.
        close_column (str, optional): a custom column name containing closing price. Defaults to "Close".
        period (int | list[int] | None, optional): the period to be defined to calculate rolling volatility. Defaults to None/[30,60,365].

    Raises:
        MissingColumnsError: if provided columns are empty
        TypeError: if dataset provided is not pandas dataframe
        ValueError: if duplicate dates are found
        EmptyDataError: if provided dataset is empty

    Returns:
        pd.DataFrame: a pandas dataframe with appended column with "VOL" in prefix with respect to period in suffix
    """
    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=date_column)

    convert_date(dataset, date_column=date_column)

    duplicate_date_check(dataset, date_column=date_column)

    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(
            dataset, date_column=date_column
        ).reset_index(drop=True)

    column_avail_check(dataset, column_name=close_column)

    returns = dataset[close_column].pct_change(fill_method=None)

    if period is None:
        period = [30, 60, 365]

    period = validate_period(period)

    period = list(dict.fromkeys(period))

    for per in period:
        dataset[f"VOL{per}"] = returns.rolling(window=per).std()

    return dataset


# %%
calculate_rolling_volatility(df).head()


# %%
def calculate_mdd(
    dataset: pd.DataFrame, date_column: str = "Date", close_column: str = "Close"
) -> float:
    """Calculates maximum drawdown of the dataset provided

    Args:
        dataset (pd.DataFrame): a pandas dataframef
        date_column (str, optional): a custom column name containing dates. Defaults to "Date".
        close_column (str, optional): a custom column name containing closing price. Defaults to 'Close'.

    Raises:
        MissingColumnsError: if provided columns are empty
        TypeError: if dataset provided is not pandas dataframe
        ValueError: if duplicate dates are found
        EmptyDataError: if provided dataset is empty

    Returns:
        float: a float value which indicated maximum drawdown
    """

    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=date_column)

    convert_date(dataset, date_column=date_column)

    column_avail_check(dataset, column_name=close_column)

    duplicate_date_check(dataset, date_column=date_column)

    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(dataset, date_column=date_column)

    running_peak = dataset[close_column].cummax()

    drawdown = (dataset[close_column] - running_peak) / running_peak

    mdd = drawdown.min()

    return mdd


# %%
def running_peak(
    dataset: pd.DataFrame, date_column: str = "Date", close_column: str = "Close"
) -> pd.DataFrame:
    """Calculates and appends running peak on the dataset provided

    Args:
        dataset (pd.DataFrame): a pandas dataframe
        date_column (str, optional): a custom column name containing dates. Defaults to "Date".
        close_column (str, optional): a custom column name containing closing price. Defaults to 'Close'.

    Raises:
        MissingColumnsError: if provided columns are empty
        TypeError: if dataset provided is not pandas dataframe
        ValueError: if duplicate dates are found
        EmptyDataError: if provided dataset is empty

    Returns:
        pd.DataFrame: appends running peak on the dataset provided
    """

    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=date_column)

    convert_date(dataset, date_column=date_column)

    column_avail_check(dataset, column_name=close_column)

    duplicate_date_check(dataset, date_column=date_column)

    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(dataset, date_column=date_column)

    dataset["Running Peak"] = dataset[close_column].cummax()

    return dataset


# %%
running_peak(df)

# %%
calculate_mdd(df)

# %% [markdown]
# Maximum Drawdown (MDD)
#
# Maximum Drawdown measures the largest percentage decline in a stock's price from a previous peak to its subsequent lowest point. it also indicated us how severe the loss was. Recovery time tells us how long the stock took to recover from that loss.

# %% [markdown]
# - At 0%: Stock is at a new or previous peak.
# - At -10%: Stock is 10% below its previous peak.
# - At -30%: Stock is 30% below its previous peak.
# - At -40%: Stock is 40% below its previous peak.


# %%
def drawdown_series(
    dataset: pd.DataFrame, date_column: str = "Date", close_column: str = "Close"
) -> pd.DataFrame:
    """Calculates drawdown of the dataset provided and appends it

    Args:
        dataset (pd.DataFrame): an OHLCV dataframe
        date_column (str, optional): _description_. Defaults to "Date".
        close_column (str, optional): _description_. Defaults to 'Close'.

    Raises:
        MissingColumnsError: if provided columns are empty
        TypeError: if dataset provided is not pandas dataframe
        ValueError: if duplicate dates are found
        EmptyDataError: if provided dataset is empty

    Returns:
        float: a dataset with appended "drawdown" column
    """

    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=date_column)

    column_avail_check(dataset, column_name=close_column)

    duplicate_date_check(dataset, date_column=date_column)

    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(dataset, date_column=date_column)

    running_peak = dataset[close_column].cummax()

    dataset["Drawdown"] = (dataset[close_column] - running_peak) / running_peak

    return dataset


# %%
drawdown_series(df).head()


# %%
def recovery_time(
    dataset: pd.DataFrame, date_column: str = "Date", close_column: str = "Close"
) -> int | None:

    validate_dataframe(dataset)

    column_avail_check(dataset, column_name=date_column)
    column_avail_check(dataset, column_name=close_column)

    convert_date(dataset, date_column=date_column)

    duplicate_date_check(dataset, date_column=date_column)

    if not check_monotonic(dataset, date_column=date_column):
        dataset = make_monotonic_increasing(dataset, date_column=date_column)

    dataset = dataset.reset_index(drop=True)

    # Calculate running peak
    running_peak = dataset[close_column].cummax()

    # Calculate drawdown
    drawdown = (dataset[close_column] - running_peak) / running_peak

    trough_idx = int(drawdown.to_numpy().argmin())

    peak_price = running_peak.iloc[trough_idx]

    recovery_candidates = dataset.iloc[trough_idx + 1 :]

    recovered = recovery_candidates[recovery_candidates[close_column] >= peak_price]

    if not recovered.empty:
        recovery_idx = recovered.index[0]
        recovery_time = recovery_idx - trough_idx
    else:
        recovery_time = None

    return recovery_time


# %%
recovery_time(df)
