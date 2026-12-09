# %%
import sys
sys.path.append("../src")
from data_validation import validate_dataframe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from typing import Literal
from pathlib import Path
import warnings
from scipy.stats import norm

# %%
PROJECT_ROOT = Path.cwd().parent

Save_Image_path: Path = (
    PROJECT_ROOT
    / 'outputs'
    /'visualization'
) 

# %%
class MissingColumnsError(Exception):
    pass

# %%
PROJECT_ROOT = Path.cwd().parent

first_20_path: Path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "yahoo_finance"
    / "first_20_companies"
)


# %%
def get_dataset(
    filepath: str | Path, 
    file_num: int
    ) -> pd.DataFrame:
    """Helper function to accessing csv files in directory

    Args:
        filepath (str): directory path to containing csv files
        file_num (int): list index number of the file list

    Returns:
        pd.DataFrame: pandas dataframe
    """
    # updated with pathlib
    dataset_dir = Path(filepath)
    csv_files = list(dataset_dir.glob('*.csv')) 

    df = pd.read_csv(csv_files[file_num])

    return df

# %%
master_df = get_dataset(first_20_path,0)

# %%
# master_df for original dataset
df = get_dataset(first_20_path,0)

# %%
def convert_date(
    dataset: pd.DataFrame, 
    errors: Literal["raise", "coerce"] = "coerce",
    date_column: str = 'Date'
) -> pd.DataFrame:
    """Converts column containing 'Date' in the dataset to pandas datetime format.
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
            
            dataset[col] = pd.to_datetime(dataset[col],errors=errors)

            break
    else:
        raise KeyError(f"No {date_column} was found in the dataset")
    
    return dataset

# %%
convert_date(df)
df['Date'].dtype

# %%
def validate_float_point(
    point: int
    ) ->bool:
    """A helper function to validate float point arg

    Args:
        point (int): an integer

    Raises:
        TypeError: raise if bool (subclass of int) or not an integer is provided
        ValueError: if the point arg is negative

    Returns:
        bool: returns true if passes exceptions else raises them
    """
    
    if isinstance(point,bool) or not isinstance(point,int):
        raise TypeError(f"Invalid type for float_points: expected int ,got {type(point).__name__}). ")
    
    if point < 0:
        raise ValueError(f'The float_point arg cannot be negative, got {point}')
    
    return True

# %%
def check_monotonic(
    dataset: pd.DataFrame,
    date_column: str = 'Date'
    ) -> bool:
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
    
    convert_date(dataset,date_column = date_column)# converts to pandas datetime 
    
    for index,col in enumerate(dataset.columns.str.strip().str.lower()):
        
        if date_column.strip().lower() == col:
            
            if pd.api.types.is_datetime64_any_dtype(dataset.iloc[:,index]): # column position
            
                is_increasing = dataset.iloc[:,index].is_monotonic_increasing

                #is_decreasing = dataset.iloc[:,index].is_monotonic_decreasing (redundant case)

                return is_increasing

    return False

# %%
check_monotonic(df)

# %%
def column_check(
    dataset: pd.DataFrame
    ) -> bool:
    """Checks required columns availability

    Args:
        dataset (pd.DataFrame): A pandas dataframe

    Returns:
        bool: returns True for "OHLCV" including "Date" & 'Ticker' is available else False
    """
    
    validate_dataframe(dataset)
    
    req_col = ['Close', 'High', 'Low', 'Open', 'Volume', 'Ticker', 'Date']
    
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
column_check(df)

# %%
convert_date(df).head()

# %%
def round_float(
    dataset: pd.DataFrame,
    r: int = 2 # default value
    ) -> pd.DataFrame:
    """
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
    """
    validate_dataframe(dataset)

    validate_float_point(r) #updated

    for col in dataset.columns:
        if pd.api.types.is_float_dtype(dataset[col]):
            dataset[col] = round(dataset[col], r)

    return dataset

# %%
round_float(df).head()

# %% [markdown]
# # Short-Term Trends
# 
# **Time Horizon:** Intraday (minutes/hours) to several weeks or months.
# 
# **Key Indicators:**
# - MA20 (20-period moving average)
# - Daily returns
# - Volatility
# - Trading volume spikes
# - News sentiment
# 
# **Financial Significance:** Helps identify recent momentum and potential trading opportunities.

# %%
def duplicate_date_check(
    dataset: pd.DataFrame,
    date_column: str = "Date"
    ):
    """Check and raises error if duplicate dates are found

    Args:
        dataset (pd.DataFrame): a pandas dataframe

    Raises:
        ValueError: raises if duplicate dates are found
    """
    if dataset[date_column].duplicated().any():
        raise ValueError(f"Duplicate dates found in column: {date_column}")

# %%
duplicate_date_check(master_df)

# %%
def validate_period(
    period: int | list[int]
    ) ->  list[int]:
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
    if isinstance(period,int):
        period = [period]
    
    # checking values inside list
    for p in period:
        if isinstance(p,bool) or not isinstance(p,int):
            raise TypeError(f"Invalid arg for period! expected int or list[int], got {type(p).__name__}")
            
        if p <= 0:
            raise ValueError("Period must be greater than zero")
    
    return period
    

# %%
def make_monotonic_increasing(
    dataset: pd.DataFrame,
    date_column: str = 'Date'
)-> pd.DataFrame:
    """A helper function to change if not monotonic increasing

    Args:
        dataset (pd.DataFrame): a pandas OHLCV dataframe containing 'Date' column.
        date_column (str): the column which contains dates in the dataset

    Returns:
        pd.DataFrame: a pandas OHLCV dataframe with converted monotonically increasing 'Date' column
    """
    return (dataset := dataset.sort_values(by=date_column,ascending=True))

# %%
def calculate_moving_average(
    dataset: pd.DataFrame,
    period: list[int] | int | None = None   # defaults to none due to risk of unexpected changes to the list(Mutable Default Argument Behavior)
    ) -> pd.DataFrame:
    """Calculates Moving Averages from Short to Long Term Trends (MA20,MA50,MA200) and appends to existing dataframe.

    Args:
        dataset (pd.DataFrame): a pandas dataframe
        period (int | list[int] | None): A single moving-average period or a list of periods.
                Defaults to [20, 50, 200] when None is provided. Removes duplicates if list is provided.

    Raises:
        ValueError: raises if period is negative or 0.
        validate_dataframe (function): raises errors if dataset is empty or not a pandas dataframe
        TypeError: raises if Period is not an integer or a list containing integers.
        
    Returns:
        pd.DataFrame: a pandas dataframe of OHLCV including moving averages of given period. 
                        if empty list is provided it simply returns the dataframe unchanged
    """
    
    validate_dataframe(dataset)
    
    convert_date(dataset) # default error = 'coerce'
    
    # important checks before rolling average
    if not check_monotonic(dataset):
        dataset = make_monotonic_increasing(dataset).reset_index(drop=True)
            
    # duplicate check 
    duplicate_date_check(dataset)
    
    #default list for period arg
    if period is None:
        period = [20,50,200]
    
    # validates period
    period = validate_period(period)
    
    period = list(dict.fromkeys(period))
    
    for i in period:
        dataset[f'MA{i}'] = dataset['Close'].rolling(window=i).mean()    
    
    return dataset

# %%
round_float(calculate_moving_average(df).head())

# %% [markdown]
# Short term analysis (MA20) helps identify recent momentum potential opportunity whereas long term analysis (MA200) is widely used and respected trend indicator.

# %% [markdown]
# A new data frame containing the selected features was createdpost calculation using “Featured used” columns. TheClose price, MA20, MA50, and MA200were plotted on a single line chart usingDate as the x-axis. Plotting all series on the same graph enables direct comparison of price movements and moving-average relationships, making bullish periods, bearish periods, and crossover signals easier to identify.
# 
# 

# %%
#For automatic plotting in Jupyter, can be removed as required
%matplotlib widget 

# %%
plt.figure(figsize=(12, 8))
plt.plot(df['Date'],df['Close'],label = 'Close')
plt.plot(df['Date'],df['MA20'],label = 'MA20')
plt.plot(df['Date'],df['MA50'],label = 'MA50')
plt.plot(df['Date'],df['MA200'],label = 'MA200')
plt.grid(True)
plt.xlabel('Timeline')
plt.ylabel('Stock Price')
plt.title("Stock Price with 20, 50 and 200-Day Moving Averages")
plt.legend()
plt.show()


# %% [markdown]
# # Definitions and interpretations
# 
# *Bearish Period*: Price < MA20 < MA50 < MA200
# -   *coordinates (approx)* = (2026,181.5)
# -  *Financial Interpretation*:  This structure suggests persistent weak and negative sentiment.
# 
# *Bullish Period*: Price > MA20 > MA50 > MA200 
# - *coordinates (approx)*= (2023,99)
# - *Financial Interpretation*: Investors generally interpret this alignment as strong upward momentum and positive market sentiment

# %%
plt.figure(figsize=(10,8))
plt.plot(df['Date'],df['MA50'],label = "MA50")
plt.plot(df['Date'],df['MA200'],label = "MA200")
plt.grid(True)
plt.xlabel("Timeline")
plt.ylabel("Stock Price")
plt.title("Death & Golden Cross")
plt.legend()
plt.show()


# %% [markdown]
# # Definitions and interpretations
# 
# *Golden Cross*: This occurs when MA50 and MA200 intersect (MA50 crosses above MA200).
# - *Financial Interpretation*:The medium-term trend has become stronger than the long-term trend, often signaling the beginning of a bullish market.
# 
# *Death Cross*: This occurs when MA50 crosses below the MA200.
# - *Financial Interpretation*: The medium-term trend has weakened relative to the long-term trend, often signaling a bearish market phase..
# 
# **Note**: ***Golden Cross(Bullish)*** always occurs when MA50 is above MA200 and ***Death Cross (Bearish)*** always occurs when MA50 is below MA200

# %% [markdown]
# To check relationship between Open,High,Low,Close and Volume , a correlation matrix measures the strength and direction of the linear relationship between variables.
# 
# *Financial Interpretation*: Highly correlated price variables often contain similar information, whereas volume may provide additional insight into market participation and liquidity.

# %%
def correlation_matrix(
    dataset: pd.DataFrame
    ) -> pd.DataFrame:
    
    # checks and raises errors (refer above functions) 
    validate_dataframe(dataset) 
    
    convert_date(dataset)
    
    duplicate_date_check(dataset)
    
    if not check_monotonic(dataset):
        dataset = make_monotonic_increasing(dataset).reset_index(drop=True)
    
    corr = dataset[['Open', 'High', 'Low', 'Close', 'Volume']].corr()
    
    return corr

# %%
round_float(correlation_matrix(df),3)

# %% [markdown]
# A *heatmap* is used to visually represent the correlation matrix. Different colors indicate the strength and direction of correlations between Open, High, Low, Close, and Volume
# 
# *Purpose*: The heatmap enables rapid identification of strongly and weakly correlated variable pairs and helps detect potential multi-collinearity among price-related features.

# %%
corr = correlation_matrix(df)
round_float(corr,r =5) # kept 5 decimal points

# %%
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap='RdBu', vmin=-1, vmax=1, center=0,linewidths= 1.5)
plt.show()

# %% [markdown]
# *Interpretation*:
#  - +1: perfect positive relationship
# -   0: no linear relationship
# -  -1: perfect negative relationship
# 
# *Financial Interpretation*: Highly correlated price variables often contain similar information, whereas volume may provide additional insight into market participation and liquidity.

# %%
scaled_volume = df['Volume'] / 1_000_000

plt.figure(figsize=(10,8))
plt.plot(df['Date'],scaled_volume,label='Volume')
plt.title('Volume Trade')
plt.ylabel('Volume (in millions)')
plt.xlabel('Time Period')
plt.grid(True)
plt.legend()
plt.show()

# %% [markdown]
# The trading volume values were scaled down to millions to improve readability and make visualization easier.
# 
# This transformation does not result in information loss because it is reversible:
# 
# *Original Volume= Displayed Volume \ 1,000,000*
# 
# The original dataset remains unchanged; scaling is applied only during visualization.

# %%
plt.figure(figsize=(10,8))

# 1st figure
plt.subplot(2,1,1)
plt.plot(df['Date'],df['Close'],label='Close',alpha = 0.5)
plt.plot(df['Date'],df['MA20'],label='MA20')
plt.plot(df['Date'],df['MA50'],label='MA50')
plt.plot(df['Date'],df['MA200'],label='MA200')
plt.xlabel('Year')
plt.ylabel('Stock Price')
plt.grid(True)
plt.legend()



# 2nd figure
plt.subplot(2,1,2)
plt.plot(df['Date'],scaled_volume,label='Volume')
plt.grid(True)
plt.xlabel('Year')
plt.ylabel('Volume (in millions)')
plt.legend()



plt.suptitle('Stock Price Trends and Trading Volume ')
plt.tight_layout()
plt.show()

# %% [markdown]
# Trading volume experienced significant spikes during mid-2024, coinciding with periods of relatively low stock prices.Several other can also be observed during other peak trading whenever the price dipped post-mid 2024.
# 
# This indicates increased trading activity during periods of price weakness. Such behavior may reflect heightened market interest, selling pressure, or potential accumulation.
# 
# However, volume alone cannot establish the direction of investor positioning or determine which investor groups benefited from these movements.

# %%
def calculate_adv( # 
    dataset: pd.DataFrame,
    period: int | list[int] = 1
    ) -> pd.DataFrame:
    """Calculates Average Daily Volume over a specified rolling window (might contain missing values depending on period).

    Args:
        dataset (pd.DataFrame): a pandas dataframe
        period (int): int or list[int] type. default at '1'. updated and a list can be provided containing integers.

    Raises:
        ValueError: period is less than or equal to zero, or dates are not monotonically increasing.
        validate_dataframe (function): raises errors if dataset is empty or not a pandas dataframe
        TypeError: period is Boolean or not an integer. 
        
    Returns:
        pd.DataFrame: a pandas dataframe
    """
    
    validate_dataframe(dataset)
    
    convert_date(dataset) # default error = 'coerce'
    
    # important checks before daily average
    if not check_monotonic(dataset):
        dataset = make_monotonic_increasing(dataset).reset_index(drop=True)
    
    # duplicate check 
    duplicate_date_check(dataset)
    
    period = validate_period(period)
    
    for i in period:
        dataset[f'ADV{i}'] = dataset['Volume'].rolling(window=i).mean()    
    
    return dataset

# %%
round_float(calculate_adv(master_df).head())

# %%
calculate_adv(df,20)
calculate_adv(df,200)
calculate_adv(df,100)
calculate_adv(df,50)

df.groupby(
    ['Date','Volume',"ADV20",'ADV200','ADV100','ADV50'],
    dropna=False
).size().reset_index().head()

# %%
scaled_adv20 = df['ADV20'] / 1_000_000
scaled_adv200 = df['ADV200'] / 1_000_000
scaled_adv50 = df['ADV50'] / 1_000_000
scaled_adv100 = df['ADV100'] / 1_000_000


plt.figure(figsize=(10,8))
#plt.plot(df['Date'],scaled_volume, label= 'Volume')
plt.plot(df['Date'],scaled_adv20,label = 'ADV20')
plt.plot(df['Date'],scaled_adv50,label = 'ADV50')
plt.plot(df['Date'],scaled_adv200,label = 'ADV200')
plt.plot(df['Date'],scaled_adv100,label = 'ADV100')
plt.grid(True)
plt.xlabel('Time Period')
plt.ylabel('Volume (in millions)')
plt.title('Average Volume Trading')
#plt.savefig(r'C:\Users\Aamir Bin Abbas\Desktop\Research & Thesis\Quantitative Stock Market Analysis\outputs\visualization\avg_volume_trading')
plt.legend()
plt.show()


# %% [markdown]
# *Average Volume Trading*
# 
# The below observations can be made from the chart: 
# 
# `ADV20`:
# - it is the most volatile as it responds quickly to daily trading volume.
# - Short-Term volume spikes are reflected more prominently.
# - It is more sensitive due to market change
# 
# `ADV50`:
# - It captures medium-term changes.
# - Individual volume spikes have less influence.
# - It responds more slowly than ADV20.
# 
# `ADV100 and ADV200`:.
# - They incorporate more historical observations.
# - They are considerably smoother
# - Short-term fluctuations have less influence.
# - They provide a broader picture of historical trading activity.
# 
# `Financial Interpretation`:
# 
# - Short-term fluctuations in ADV20 indicate that trading activity is sensitive to changes in market participation and noise.
# - ADV50 provides a more balanced view of trading activity by reducing the influence of individual volume spikes.
# - ADV100 and ADV200 provide a broader perspective on historical trading activity and help identify longer-term volume trends.
# - A decline in shorter-term ADV relative to longer-term ADV may indicate reduced recent trading activity compared to its historical average.
# - High ADV: Generally indicates greater liquidity and trading activity compared with stocks having lower ADV.
# - Low ADV: Generally indicates lower liquidity and trading activity, potentially making it harder to execute large
# 
# However, these indicators alone cannot establish whether a stock has high or low liquidity, as liquidity also depends on other factors.

# %%
ratio = df['ADV20'] / df['ADV200']

# %%
plt.figure(figsize=(10,8))

#plt.plot(df['Date'],scaled_volume, label= 'Volume')
#plt.plot(df['Date'],scaled_adv20,label = 'ADV20')
plt.plot(df['Date'],scaled_adv200,label = 'ADV200')
plt.plot(df['Date'],ratio,label = 'RATIO')
plt.grid(True)
plt.xlabel('Time Period')
plt.ylabel('Volume (in millions)')
plt.title('Average Volume Trading')
plt.legend()
plt.show()

# %%
plt.figure(figsize=(12, 6))

plt.bar(df['Date'], scaled_volume,width=1)

plt.xlabel('Date')
plt.ylabel('Trading Volume')
plt.title('Daily Trading Volume(in millions)')
#plt.savefig(r'C:\Users\Aamir Bin Abbas\Desktop\Research & Thesis\Quantitative Stock Market Analysis\outputs\visualization\daily_volume_trading')
plt.grid(axis='y')
plt.show()

# %% [markdown]
# *Daily Trading Volume Analysis*
# 
# The daily trading volume bar chart appears visually dense due to the high frequency of observations across the selected period. However, some patterns can still be identified.
# 
# Trading volume appears relatively elevated during early and late 2023, followed by a decline toward the end of the observed period.
# 
# Although the chart does not reveal a particularly distinct or consistent pattern, it provides a basic overview of changes in daily trading activity over time.

# %%
def volume_spike(
    dataset: pd.DataFrame,
    avg_daily_volume: str = "ADV20",
    volume_column: str= 'Volume' 
    ) -> pd.DataFrame:
    
    """Produces a dataset with Volume Spike. To calculate,the dataset provided must have calculated average daily volume

    Args:
        dataset (pd.DataFrame): a pandas data frame of OHLCV stock data.
        avg_daily_volume (str): the name of column containing 'average daily volume' in the dataset.Defaults to 'ADV20'(20 day rolling average daily volume)
        volume_column (str): the name of column containing the volume data of the stock dataset provided.Defaults to 'Volume'
    
    Raises:
        validate_dataframe (function): raises errors if dataset is empty or not a pandas dataframe
        MissingColumnsError: raises if Volume or average daily volume column is missing from dataset provided
        
    Returns:
        _type_: a pandas dataframe 
    """
    validate_dataframe(dataset)
    
    if not check_monotonic(dataset):
        dataset = make_monotonic_increasing(dataset).reset_index(drop=True)
    
    if avg_daily_volume not in dataset.columns:
        raise MissingColumnsError(f"The column {avg_daily_volume} is not available in dataset provided")

    if volume_column not in dataset.columns:
        raise MissingColumnsError(f"The column {volume_column} is not available in dataset provided")
    
    #volume_df = dataset[[volume_column, avg_daily_volume]].where(dataset[volume_column] > (2 * dataset[avg_daily_volume]), np.nan).dropna() # can be used in returned if only to view the dataframe
    
    dataset['Volume_Spike'] = dataset[volume_column].where(dataset[volume_column] > (2 * dataset[avg_daily_volume]),np.nan)
    
    return dataset

# %%
volume_spike(df).tail()

# %%
scaled_volume_spike = df['Volume_Spike'] / 1_000_000

plt.figure(figsize=(14, 6))

plt.bar(df['Date'], scaled_volume_spike, label='Volume Spikes',width=20,color = 'CRIMSON')
plt.plot(df['Date'], scaled_volume, label='Volume')
plt.plot(df['Date'], scaled_adv20, label='ADV20')

plt.xlabel('Year')
plt.ylabel('Volume (Millions)')
plt.title('Volume Spikes')
plt.legend()
plt.grid(True,)
#plt.savefig(r'C:\Users\Aamir Bin Abbas\Desktop\Research & Thesis\Quantitative Stock Market Analysis\outputs\visualization\volume_spike')
plt.show()

# %% [markdown]
# The purpose of this visualization helps identify abnormal trading activity and provides insight into whether significant market events were accompanied by unusually high investor participation.

# %%
def rvol(
    dataset: pd.DataFrame,
    adv_column: str = 'ADV20',
    volume_column: str = "Volume"
    ) -> pd.DataFrame:
    """Appends Relative Volume Analysis on the provided dataframe.

    Args:
        dataset (pd.DataFrame): pandas dataframe
        adv_column (str): target column containing "average daily volume".Default is "20 day rolling average daily volume"
        volume_column (str): the target column containing "Volume" of the stock data.

    Returns:
        pd.DataFrame: pandas dataframe appended with "Relative Volume Analysis"
    """
    validate_dataframe(dataset)
    
    duplicate_date_check(dataset)
    
    if not check_monotonic(dataset):
        dataset = make_monotonic_increasing(dataset).reset_index(drop=True)
        
    if adv_column not in dataset.columns:
        raise MissingColumnsError(f"The dataset must have 'Average Daily Volume' : {adv_column}")
    
    if volume_column not in dataset.columns:
        raise MissingColumnsError(f"The dataset must have 'Volume' : {volume_column}")
    
    adv = dataset[adv_column]
    valid_adv = np.isfinite(adv) & (adv > 0) # validates the adv column 

    dataset['RVOL'] = dataset[volume_column] / adv.where(valid_adv)
    
    return dataset

# %%
round_float(rvol(df)).head()

# %%
df.loc[df['RVOL'] > 1, ['Date', 'RVOL']].head()

# %%
df.loc[df['RVOL'] > 3, ['Date', 'RVOL']].head()

# %%
(df.loc[df['RVOL'] > 2, ['Date', 'RVOL']]).head()

# %%
plt.figure(figsize=(14, 6))

plt.plot(df['Date'], df['RVOL'], label='RVOL')

plt.axhline(1, color='blue', linestyle='--', label='Normal (1x)')
plt.axhline(2, color='orange', linestyle='--', label='Spike Threshold (2x)')
plt.axhline(3, color='red', linestyle='--', label='Extreme Activity (3x)')

plt.xlabel('Date')
plt.ylabel('Relative Volume')
plt.title('Relative Volume Analysis')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# %% [markdown]
# `Relative Volume Analysis:`
# 
# The Relative Volume Analysis indicates that extreme trading activity (RVOL > 3) was observed on 4 occasions, while trading volume exceeded the defined spike threshold (RVOL > 2) on 28 occasions for the selected stock.
# 
# These observations suggest that periods of unusually high trading activity occurred throughout the study period, although their frequency and intensity varied.
# 
# 
# *Financial Interpretation*:
# 
# The observed volume spikes indicate periods of significantly elevated trading activity, suggesting increased market participation and investor interest in the selected stock.
# 
# The 28 occurrences above the 2× ADV20 threshold indicate that trading activity substantially exceeded its recent average on multiple occasions. Furthermore, the 4 extreme occurrences above 3× ADV20 suggest isolated periods of particularly intense trading activity.
# 
# Such increases in trading volume may be associated with:
# 
# - Earnings announcements and corporate disclosures.
# - Significant economic or financial news.
# - Changes in investor sentiment.
# - Institutional trading activity.
# - Market uncertainty or unexpected events.
# 
# These observations highlight periods of unusual market activity that may warrant further investigation alongside price movements and relevant market events.
# 
# However, elevated trading volume alone does not establish whether market sentiment was bullish or bearish, nor does it confirm the presence of institutional activity or specific news events.

# %%
def calculate_returns(
    dataset: pd.DataFrame,
    date_column: str = 'Date',
    close_column: str = "Close"
) -> pd.DataFrame:
    """Calculates Percentage of Returns (daily , monthly and yearly) of the stock dataset and appends the column.

    Args:
        dataset (pd.DataFrame): pandas dataframe of OHLCV stock.
        date_column (str): the target column must be the "Date" column of the dataset.Default is "Date"
        close_column (str): the target column must be the closing price of OHLCV stock dataset.Default is 'Close' 

    Returns:
        pd.DataFrame: pandas dataframe
    """
    validate_dataframe(dataset)
    
    convert_date(dataset,date_column = date_column)
    
    duplicate_date_check(dataset, date_column = date_column)
    
    if not check_monotonic(dataset):
        dataset = make_monotonic_increasing(dataset).reset_index(drop=True)
        
    if close_column not in dataset.columns:
        raise MissingColumnsError(f"The column named {close_column} is missing from the dataset")
    
    if date_column not in dataset.columns:
        raise MissingColumnsError(f"The column named {date_column} is missing from the dataset")
    
    dataset['Daily_Return'] = dataset[close_column].pct_change(fill_method=None) * 100
    
    # monthly return
    monthly_df = dataset.resample('ME', on=date_column)[[close_column]].last()

    monthly_returns = monthly_df[close_column].pct_change(fill_method=None) * 100

    monthly_dates = dataset.groupby(
        dataset[date_column].dt.to_period('M')
    )[date_column].max()

    monthly_return_map = pd.Series(
        monthly_returns.values,
        index=monthly_dates.values
    )

    dataset['Monthly Return'] = dataset[date_column].map(monthly_return_map)
        
    # yearly return
    yearly_df = dataset.resample('YE', on=date_column)[[close_column]].last()

    yearly_returns = yearly_df[close_column].pct_change(fill_method=None) * 100

    yearly_dates = dataset.groupby(
        dataset[date_column].dt.to_period('Y')
    )[date_column].max()

    yearly_return_map = pd.Series(
        yearly_returns.values,
        index=yearly_dates.values
    )
    
    dataset['Yearly Return'] = dataset[date_column].map(yearly_return_map)
    
    return dataset

# %%
calculate_returns(df).head()

# %%
round_float(calculate_returns(df)).head()

# %%
df.loc[:, ['Date', 'Close', 'Daily_Return', 'Monthly Return', 'Yearly Return']]

# %%
plt.figure(figsize=(14, 7))

plt.plot(
    df['Date'],
    df['Daily_Return'],
    label='Daily Return (%)',
    linewidth=0.8
)

plt.plot(
    df['Date'],
    scaled_volume,
    label='Scaled Volume',
    alpha=0.7
)

plt.axhline(0, color='magenta', linestyle='--', label='0% Return')
plt.axhline(5, color='red', linestyle='--', label='+5% Return')
plt.axhline(-5, color='black', linestyle='--', label='-5% Return')

plt.title('Daily Returns vs Scaled Trading Volume')
plt.xlabel('Date')
plt.ylabel('Value')
plt.legend()
plt.grid(alpha=0.3)
#plt.savefig(r'C:\Users\Aamir Bin Abbas\Desktop\Research & Thesis\Quantitative Stock Market Analysis\outputs\visualization\Daily_Returns_vs_Scaled_Trading Volume')
plt.show()

# %% [markdown]
# ### Key Observations
# 
# 1. **Volatility Regimes:** Early–mid 2024 shows relatively concentrated daily returns, while 2025–2026 exhibits more frequent price spikes and elevated trading activity.
# 
# 2. **Price-Volume Confirmation:** Positive or negative return spikes accompanied by elevated relative volume indicate increased market participation during significant price movements.
# 
# 3. **Unusual Volume Events:** A notable ~10x relative-volume spike in mid-2024 occurred with limited price movement, potentially indicating opposing buying and selling pressure or large transactions.
# 
# **Financial Interpretation:** Price movements combined with relative volume provide better insight into market activity than either indicator independently. These observations warrant further investigation rather than establishing definitive market behaviour.

# %%
(df['Daily_Return'] < 0).head()

# %%
def up_days(
    dataset: pd.DataFrame,
    daily_return_column: str = 'Daily_Return'
    ) -> pd.DataFrame:
    """A helper function that produces 'Up Days' dataframe (Close_t > Close_t-1). The dataframe must contain calculated "Daily returns"

    Args:
        dataset (pd.DataFrame): a pandas OHLCV dataframe
        daily_return_column (str): target column with calculated 'Daily Return'. Default is "Daily_Return"

    Raises:
        ValueError: Raises error is the "Daily_Return" column is not found

    Returns:
        pd.DataFrame: returns dataframe contain Up Days
    """

    # validation function for dataset
    validate_dataframe(dataset)
    
    if daily_return_column not in dataset.columns:
        raise MissingColumnsError(f'No column found: required column: must be {daily_return_column}')
    
    return dataset[dataset[daily_return_column] > 0]

# %%
up_days(df).head()

# %%
def down_days(
    dataset: pd.DataFrame,
    daily_return_column: str = "Daily_Return"
    ) -> pd.DataFrame:
    
    """A helper function that produces 'Down Days' dataframe (Close_t < Close_t-1).The dataframe must contain calculated "Daily returns"

    Args:
        dataset (pd.DataFrame): a pandas OHLCV dataframe
        daily_return_column (str): target column with calculated 'Daily Return'. Default is "Daily_Return"

    Raises:
        ValueError: Raises error is the "Daily_Return" column is not found

    Returns:
        pd.DataFrame: returns dataframe contain Down Days
    """

    # validation function for dataset
    validate_dataframe(dataset)
    
    if daily_return_column not in dataset.columns:
        raise MissingColumnsError(f'No column found: required column =  {daily_return_column}')
    
    return dataset[dataset[daily_return_column] < 0]

# %%
down_days(df).head()

# %%
def avg_up_volume(
    dataset: pd.DataFrame,
    float_points: int = 2,
    volume_col: str = 'Volume'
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
    
    return round(up_days(dataset)[volume_col].mean(),float_points)


# %%
def avg_down_volume(
    dataset: pd.DataFrame,
    float_points: int = 2,
    volume_col: str = 'Volume'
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

    return round(down_days(dataset)[volume_col].mean(),float_points)


# %%
avg_up_volume(df,5)

# %%
avg_down_volume(df,5)

# %%
scaled_up_avg_volume = avg_up_volume(df) / 1_000_000 
scaled_down_avg_volume = avg_down_volume(df) / 1_000_000 

categories = ['Up Days', 'Down Days']
average_volumes = [scaled_up_avg_volume, scaled_down_avg_volume]

plt.figure(figsize=(12, 8))

plt.bar(categories, average_volumes, color=['crimson', 'blue'])

plt.legend(['Average Volume'])
plt.grid(axis='y')
plt.xlabel('Day Category')
plt.ylabel('Average Volume (Millions)')
plt.title('Average Trading Volume: Up Days vs Down Days')
#plt.savefig(Save_Image_path / "Average_Trading_Volume.png", format="png")
plt.show()

# %% [markdown]
# Average trading volume on up days (approximately 2.0 million shares) is slightly higher than on down days (approximately 1.9 million shares) over the observed historical period. This indicates a modest difference in average trading activity between positive and negative return days.
# 
# *Purpose*: The visualization helps determine whether market participants were more active during price increases or price decreases, providing insight into the dominant market pressure throughout the analysis period.

# %%
calculate_returns(df).head()

# %%
def cumulative_return(
    dataset: pd.DataFrame,
    float_point: int = 2,
    close_column: str = 'Close',
    date_column:str = 'Date'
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
        ValueError: raises if 'start_value' is 0 
        ValueError: raises if 'start_value' is negative

    Returns:
        int | float: returns cumulative return of the provided dataset can be a float or int
    """
    validate_dataframe(dataset)

    if date_column not in dataset.columns:
        raise MissingColumnsError(f'No column name {date_column} was found in the dataset') 
    
    if not check_monotonic(dataset,date_column):
        dataset = make_monotonic_increasing(dataset).reset_index(drop=True)
        
    duplicate_date_check(dataset, date_column = date_column)
    
    if close_column not in dataset.columns:
        raise MissingColumnsError(f'No column name {close_column} was found in the dataset') # can be made more independent check than specific
    
    validate_float_point(float_point)
    
    start_value = dataset[close_column].iloc[0]
    
    if not np.isfinite(start_value) or start_value <= 0:
        raise ValueError(f"Invalid Starting Value, got {start_value}")
    
    end_value = dataset[close_column].iloc[-1]
    
    if not np.isfinite(end_value) or end_value <= 0:
        raise ValueError(f"Invalid Starting Value, got {end_value}")
    
    return round((((end_value/ start_value) - 1) * 100),float_point)


# %% [markdown]
# - Positive cumulative return indicates overall growth during the analysis period.
# - Negative cumulative return indicates an overall decline during the analysis period.
# - A value of zero indicates no net change in investment value.

# %% [markdown]
# Return metrics evaluate stock performance across different investment horizons. Together, these metrics help assess profitability and investment performance through time. `cumulative return` measures the total growth achieved over the entire investment period.

# %%
cumulative_return(df)

# %% [markdown]
# The stock recorded a cumulative price return of 15.34% over the observed historical period, indicating an overall appreciation in its closing price from the beginning to the end of the dataset.

# %%
def mean_daily_return(
    dataset: pd.DataFrame,
    float_point: int = 2,
    daily_return_columns: str = 'Daily_Return'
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
    
    if daily_return_columns not in dataset.columns:
        raise MissingColumnsError(f'No column name {daily_return_columns} was found in the dataset')# can be made more independent check than specific
    
    validate_float_point(float_point)

    return round(dataset[daily_return_columns].mean(),float_point)

# %% [markdown]
# *Mean Daily Return*: Mean return measures the average daily return and represents the central tendency of the return distribution.

# %%
mean_daily_return(df)

# %% [markdown]
# *Financial Interpretation*: The mean return provides an estimate of the stock's average daily performance. However, the means alone does not indicate the variability or risk associated with those returns.

# %%
def calculate_moving_std(
    dataset: pd.DataFrame,
    period: int | list[int] | None = None,
    date_column: str = 'Date',
    daily_return_column: str = 'Daily_Return'
    ) -> pd.DataFrame:
    """Calculates Moving Standard Deviation. defaults to (SD20,SD50,SD200) and appends to existing dataframe. Must be ran after adding "Daily Returns"

    Args:
        dataset (pd.DataFrame): a pandas dataframe of stock OHLCV
        period (int | list[int] | None): time period to be calculated.Default is a [20,50,200].

    Raises:
        ValueError: raises if dataset if not monotonically increasing
        validate_dataframe (function): raises errors if dataset is empty or not a pandas dataframe
        MissingColumnsError: if no column named 'Daily_Return' is available
        date_column (str): the column name which contains "time period" or trading "dates" in the stock dataset.Defaults to "Date"
        daily_return_column (str): the column which contains calculated daily return of the stock dataset.Defaults to "Daily_Return"
        
    Returns:
        pd.DataFrame: a pandas dataframe with appended with rolling SD's
    """
    validate_dataframe(dataset)
    
    if daily_return_column not in dataset.columns:
        raise MissingColumnsError(f'No column named {daily_return_column} was found')
    
    if date_column not in dataset.columns:
        raise MissingColumnsError(f'No column named {date_column} was found')
    
    convert_date(dataset,date_column = date_column) # default error = 'coerce'
    
    # important checks before rolling average
    if not check_monotonic(dataset):
        dataset =  make_monotonic_increasing(dataset).reset_index(drop=True)
    
    # duplicate check 
    duplicate_date_check(dataset)
    
    if period is None:
        period  = [20,50,200] # default period
    
    period = validate_period(period)

    for per in period:
        dataset[f'SD{per}'] = dataset[daily_return_column].rolling(window=per).std()    
        
    return dataset

# %% [markdown]
# Standard deviation measures how dispersed returns are around the mean return.
# 
# *Interpretation*
# 
# - Higher standard deviation indicates greater volatility in daily returns.
# - Lower standard deviation indicates more stable returns.
# - A value close to zero suggests returns remain close to their average value.

# %%
round_float(calculate_moving_std(df)).head()

# %% [markdown]
# *Financial Interpretation*
# 
# Higher standard deviation indicates greater uncertainty and risk, while lower standard deviation suggests more predictable stock performance.

# %%
plt.figure(figsize=(12,8))

plt.plot(df['Date'],df['SD20'],label = 'SD20')
plt.plot(df['Date'],df['SD50'],label = 'SD50')
plt.plot(df['Date'],df['SD200'],label = 'SD200')
#plt.plot(df['Date'],df['Daily_Return'],label = 'Daily Return')

plt.xlabel('Timeline')
plt.ylabel('Standard Deviation of Daily Returns')
plt.title('Rolling Standard Deviation of Daily Returns')

plt.grid(True)
plt.legend()
#plt.savefig(Save_Image_path/'Rolling_Standard_Deviation_of_Daily_Returns.png',format = 'png')
plt.show()

# %% [markdown]
# *Observation from the graph*:
# 
# The rolling standard deviation reveals changes in the stock's volatility across different time horizons.
# 
# - *Short-term volatility (SD20)*: Exhibits considerable fluctuations, with sharp volatility(noise) spikes in mid-2025 and mid-2026. It also falls below 1.0 in late 2024, indicating a period of relatively low short-term volatility.
# 
# - *Medium-term volatility (SD50)*: Displays smoother movements, capturing more sustained changes in volatility. Its increase to approximately 3.1 in mid-2026 suggests that elevated volatility extended beyond a short-lived fluctuation.
# 
# - *Long-term volatility (SD200)*: Remains comparatively stable between approximately 1.6 and 2.3, providing a broader perspective on historical volatility.
# 
# *Overall finding*: Short-term volatility experienced substantially greater fluctuations than long-term volatility, particularly in mid-2026. The divergence between SD20 and SD200 suggests a period of elevated recent risk relative to the stock's longer-term volatility baseline.

# %% [markdown]
# A histogram with a Kernel Density Estimation (KDE) curve is used to visualize the distribution of daily returns.
# 
# - The histogram shows how frequently different return values occur.
# - The KDE curve provides a smooth approximation of the underlying distribution shape.

# %%
df['Daily_Return']

# %%


# %%
def log_returns(
    dataset: pd.DataFrame,
    date_column: str = 'Date',
    close_column: str = 'Close'
) -> pd.DataFrame:
    """Calculates Log Returns (daily , monthly and yearly) of the stock dataset and appends the column

    Args:
        dataset (pd.DataFrame): pandas dataframe of stock OHLCV 
        close_column (str): the column name which contains closing price of stock dataset.Default to 'Close'
        date_column (str): the column name which contains "dates" of the dataset.Defaults to "Date"
        
    Returns:
        pd.DataFrame: pandas dataframe with log returns appended on the dataset
    """
    validate_dataframe(dataset)
    
    convert_date(dataset,date_column = date_column)
    
    if not check_monotonic(dataset, date_column = date_column):
        dataset = make_monotonic_increasing(dataset).reset_index(drop=True)
        
    if close_column not in dataset.columns:
        raise MissingColumnsError(f'the {close_column} is missing from dataset')

    if date_column not in dataset.columns:
        raise MissingColumnsError(f'the {date_column} is missing from dataset')
    
    duplicate_date_check(dataset, date_column= date_column) # must not contain duplicate dates else raises error
    
    # updated
    current_price = dataset[close_column]
    previous_price = current_price.shift(1)
    
    valid_prices = ( np.isfinite(current_price) & (current_price > 0) & np.isfinite(previous_price) & (previous_price > 0) )
    
    #logarithm of the ratio of consecutive closing prices
    daily_log_return = np.log(current_price /previous_price)
    
    dataset['Daily Log Return']  = pd.Series(daily_log_return , index = dataset.index).where(valid_prices)
    
    # ............................monthly return...............................
    
    monthly_df = dataset.resample('ME', on = date_column)[[close_column]].last()

    current_price = monthly_df[close_column]
    previous_price = current_price.shift(1)

    valid_prices = ( np.isfinite(current_price) & (current_price > 0) & np.isfinite(previous_price) & (previous_price > 0) )
    
    monthly_returns = pd.Series(np.log(current_price / previous_price), index=monthly_df.index).where(valid_prices)
    
    monthly_dates = dataset.groupby(
        dataset[date_column].dt.to_period('M')
    )[date_column].max()

    monthly_return_map = pd.Series(
        np.asarray(monthly_returns),
        index=monthly_dates.values
    )

    dataset['Monthly Log Return'] = dataset[date_column].map(monthly_return_map)
        
    # .............................yearly return...............................
    
    yearly_df = dataset.resample('YE', on=date_column)[[close_column]].last()
    
    current_price = yearly_df[close_column]
    previous_price = current_price.shift(1)
    
    valid_prices = ( np.isfinite(current_price) & (current_price > 0) & np.isfinite(previous_price) & (previous_price > 0) )
    
    yearly_returns = pd.Series(np.log(current_price / previous_price), index=yearly_df.index).where(valid_prices)

    yearly_dates = dataset.groupby(
        dataset[date_column].dt.to_period('Y')
    )[date_column].max()

    yearly_return_map = pd.Series(
        np.asarray(yearly_returns),
        index=yearly_dates.values
    )
    
    dataset['Yearly Log Return'] = dataset[date_column].map(yearly_return_map)
    
    return dataset

# %% [markdown]
# Both Log and Percentage return calculate identically but the purposes are different such as:
# 
# - *Additivity*: Log returns across consecutive periods can be added to calculate the total log return.
# - *Mathematical convenience*: They work particularly well in statistical and financial modelling.
# - *Comparability*: They express price changes proportionally rather than in absolute currency amounts.
# 
# Please note that `Log Return` does not tell whether a stock is fundamentally good or bad investment.It measures the proportional change in its price.

# %%
log_returns(df).head().tail()

# %%
plt.rc('font', family='Tahoma')
plt.figure(figsize = (12,8))


sns.kdeplot(data = df,
            x = df['Daily Log Return'],
            y = df['RVOL'],
            fill = True,
            color='crimson',
            )

plt.axvline(0,color = 'black',linestyle = '--',linewidth=1)

plt.axhline(1, color='black', linestyle='--', linewidth=1)

plt.title('Daily Log Return vs. Relative Volume (RVOL)')
plt.ylabel('Relative Volume')
plt.xlabel('Daily Log Return')
plt.grid(zorder = 0,alpha =0.5)
#plt.savefig(Save_Image_path / "Daily_Log_Return_vs_Relative_Volume_(KDE).png")
plt.show()

# %% [markdown]
# KDE estimates where some observations will be concentrated around particular combinations of returns and RVOL (Relative Volume Analysis).
# - Darker or more concentrated regions indicate higher estimated density.
# - Lighter outer regions indicate lower estimated density.
# 
# *Graph Explanation (Bivariate KDE)*:
# 
# The darker the color the higher the density.
# 
# The dashed lines divide the graph into 4 different quadrants:
# - I (right top) = High RVOL. price increased while trading activity was above average.
# - II (left top) = High RVOL. price decreased while trading activity was above average.
# - III (left bottom) = Low RVOL. price declines while trading activity was below average.
# - IV (right bottom) = Low RVOL. price increased while trading activity was below average.
# 
# These regions helps to investigate whether price movements coincide with unusually high or low trading activity.
# 
# 1. Y-axis (RVOL):
# - 0.5 = half the average volume
# - 1.0 = average volume 
# - 2.0 = twice the average volume
# 
# The dashed horizontal line at 1 separates below average and above average trading activity.
# 
# 2. X-axis (Daily Log Return):
# - 0.00 = no price change.
# - +0.02 = approximately 2.02% gain.
# - -0.02 = approximately 1.98% loss.
# 
# *Interpretation of the above graph*:
# 
# 1. The highest density is near zero daily log return as the darkest region can be observed around coordinated `(x = 0.00, y = 0.7-0.9)`. Its financial interpretation can be many trading days can be observed with relatively modest price changes without unusual high trading activity.
# 2. Most of the density is below RVOL = 1 as it can be observed with darker regions sitting below the horizontal dashed line at RVOL = 1 which suggest that below average trading volume is common. However please note that the darkest represents highest density not necessarily it covers every observation.
# 3. High-volume observations are less concentrated as can be observed in the graph with lighter regions site above 1. It can be interpreted as high trading activity are less common than days with ordinary or below average activity.
# 4. The density is concentrated around zero returns on both sides as can be seen in the intersection of the dashes line. It cna be interpreted as there is no obvious directional relationship visible between higher RVOL and positive and negative returns.    

# %%
plt.rc('font', family='Tahoma')
plt.figure(figsize = (12,8))


sns.kdeplot(data = df,
            x = df['Monthly Log Return'],
            y = df['RVOL'],
            fill = True,
            color='crimson',
            legend= True,
            )

plt.axvline(0,color = 'black',linestyle = '--',linewidth=1)

plt.axhline(1, color='black', linestyle='--', linewidth=1)

plt.title('Monthly Log Return vs. Relative Volume (RVOL)')
plt.ylabel('Relative Volume')
plt.xlabel('Monthly Log Return')
plt.grid(zorder = 0,alpha =0.5)
#plt.savefig(Save_Image_path / "Monthly_Log_Return_vs_Relative_Volume_(KDE).png")
plt.show()

# %% [markdown]
# Interesting observation can be seen between `Monthly KDE` and `Daily KDE`. Monthly KDE extends and more spread out because monthly returns measures price change across a month whereas daily returns measure changes across one trading day.Please note that this does not mean the stock has become volatile.

# %% [markdown]
# 1. *Graphical Interpretation*:
#    1. Broader Central Tendency can be observed as darker regions are more spread compared to `daily returns`. This suggests that most concentrations are assosiated with relatively modest monthly returns and RVOL around above its average reference level.(same as daily return with less spread)
#    2. The distribution extends considerably in both direction which suggests larger price movements become more visible over a month horizon.(same with daily return).
#    3. Isolated region around RVOL = 3: it represents a separate around negative monthly return around negative return. It is reflecting one or more unusual observation

# %%
df.query('`Monthly Log Return` > -0.1').head()

# %%
plt.figure(figsize=(12,8))

plt.hist(df['Daily Log Return'] , edgecolor = 'black',label = 'Daily log')

plt.xlabel('Return value')    
plt.ylabel('Number of observation')
plt.title("Distribution of Daily Log Returns")
plt.legend()
plt.grid(axis = 'y')

plt.show()

# %% [markdown]
# *Graphical Interpretation*
# 
# 1. Central Peak around 0.00: majority of `daily log returns` are concentrated around zero. This can be interpreted as The stock typical daily price is relatively small and large daily gain and losses occur less frequently.
# 2. Main Spread around -0.05 and +0.05: it represents daily returns between approximately -5% and +5% in log-return terms.It main concentration of observed returns that most observed daily movements occur within this range.
# 3. Extreme Tails (around -0.1 to +0.15): it represents extreme daily movements

# %%
plt.figure(figsize=(12,8))

plt.hist(
    df['Daily Log Return'],
    edgecolor = 'black',
    label = 'Daily log'
    )

sns.kdeplot(data = df,
            x = df['Daily Log Return'],
            y = df['RVOL'],
            fill = True,
            color='crimson',
            )

plt.axvline(0,color = 'black',linestyle = '--',linewidth=1)

plt.axhline(1, color='black', linestyle='--', linewidth=1)

plt.xlabel('Return value')    
plt.ylabel('Number of observation')
plt.title("Histogram and KDE Plot")
plt.legend()
plt.grid(axis = 'y')

plt.show()

# %%
plt.figure(figsize=(12, 8))

sns.histplot(
    x = df['Daily Log Return'],
    bins=50,
    stat='density',
    element='step',
    fill=False,
)

sns.kdeplot(
    x =df['Daily Log Return'],
    color='red',
    linewidth=2
)

plt.xlabel('Daily Log Return')
plt.ylabel('Probability Density')
plt.title('Distribution of Daily Log Returns')
plt.grid(axis = 'y', alpha=0.5)
#plt.savefig(Save_Image_path/'Distribution_of_Daily_return_KDEandHist.png')
plt.show()

# %% [markdown]
# A histogram with a Kernel Density Estimation (KDE) curve is used to visualize the distribution of daily returns.
# 
# - The histogram shows how frequently different return values occur.
# - The KDE curve provides a smooth approximation of the underlying distribution shape.
# 
# The histogram and KDE curve help evaluate:
# 
# - The center of the distribution (Mean Return)
# - The spread of returns (Standard Deviation)
# - Distribution asymmetry (Skewness)
# - Presence of heavy tails and extreme observations (Kurtosis)
# 
# 
# *Interpretation*:
# 
# - A narrow distribution indicates lower volatility.
# - A wide distribution indicates higher volatility.
# - A symmetric shape suggests low skewness.
# - A longer right tail suggests positive skewness.
# - A longer left tail suggests negative skewness.
# - Thick tails indicate a greater likelihood of extreme returns.
# 
# *Financial Interpretation*
# 
# The histogram and KDE curve provide insight into the risk and behavior of stock returns. Investors can assess whether returns are stable, highly volatile, symmetric, or prone to extreme gains and losses.

# %% [markdown]
# *Sample quantiles*: Your actual daily log returns, sorted from smallest to largest.They represent the actual sorted values observed in your collected dataset and usually sits at 'y axis' of the plot. 

# %%
sorted_daily_log: pd.Series = df['Daily Log Return'].dropna().sort_values(ascending=True) # sample quantiles

sorted_daily_log.head()

# %% [markdown]
# *Theoretical Quantiles*: Expected values predicted by a mathematical distribution, which usually sit on the **x-axis** of a Q–Q plot. 
# 
# For $n$ observations, you first find the plotting probability for each rank using:
# $$p_i = \frac{i - 0.5}{n}$$
# 
# Where:
# - $n$ = total number of observations
# - $i$ = rank of the observation, starting at 1
# - $p_i$ = cumulative probability associated with that rank
# 
# Finally, plug $p_i$ into the inverse CDF ($F^{-1}(p_i)$) of your reference distribution to get the actual theoretical quantile.

# %%
"""plotting_probabilities = pd.Series()

for rank,value in enumerate(sorted_daily_log,start = 1):
    plotting_probabilities.loc[rank] = (rank-0.5)/ len(sorted_daily_log) # type: ignore
    
print(plotting_probabilities.head())
print(len(plotting_probabilities))"""

# updated with vectorization
rank = np.arange(1,len(sorted_daily_log) + 1) # excludes the end value

plotting_probabilities = (rank - 0.5) / len(sorted_daily_log)
    
print(pd.Series(plotting_probabilities)) 
print(len(plotting_probabilities))

# %%
theoretical_quantiles = norm.ppf(plotting_probabilities)

# %% [markdown]
# Finally, plug $p_i$ into the inverse CDF ($F^{-1}(p_i)$) of your reference distribution to convert each probability into a theoretical quantile (e.g., a standard normal z-score).

# %% [markdown]
# | X-axis | Y-axis |
# | :--- | :--- |
# | Theoretical normal quantiles | Observed sample quantiles |

# %%
plt.figure(figsize=(12,8))


plt.scatter(
    x = theoretical_quantiles,
    y = sorted_daily_log, # sample quantiles
    c = sorted_daily_log,
    cmap= 'viridis',
    alpha = 1
)

plt.title('Q-Q Plot for Daily Log Return')

plt.xlabel('Theoretical Normal Quantiles')
plt.ylabel('Observed Sample Quantile')

plt.grid()
#plt.savefig(Save_Image_path/'QQ_Plot_for_Daily_Log_Return.png')

plt.show()

# %% [markdown]
# The Q-Q Plot is used to determine whether stock returns follow a normal distribution, which is a common assumption in many financial and risk models.   
# 
# *Graphical Interpretation*:
# 
# - Most of the point in the middle follow a relatively straight pattern which suggests the central portion of daily log return of the current stock is approximately normal.
# - No noticeable deviation at the lower end including an observation around -0.1 which suggests unusually large negative returns compared with what a normal distribution would predict
# - The upper tail also deviates considerably, particularly the observation around +0.156 which suggests unusually large positive returns.
# 
# Daily log returns appear approximately normal in the center of the distribution but exhibit noticeable tail deviations, indicating heavier tails than a normal distribution. 
# Financially the stock carries significant tail and gap risk meaning violent single day price swings happen far more often than standard risk model prediction.

# %%
def daily_cumulative_return(
    dataset: pd.DataFrame,
    close_column: str = "Close" 
)-> pd.DataFrame:
    
    """Calculates "daily" cumulative returns. Cumulative returns will preserve NaN value if missing values are found in "Close"

    Raises:
        MissingColumnsError: raises error if a "Close" columns is missing
        ValueError: if the Starting value of "Close" is infinite,-infinite or 'nan'
        ValueError: Starting Value of the 'Close' column must be greater than 0

    Returns:
        pd.DataFrame : a pandas dataframe with appended "Cumulative_Return" calculated column
    """
    
    validate_dataframe(dataset)

    if not check_monotonic(dataset):
        dataset = make_monotonic_increasing(dataset).reset_index(drop=True)

    duplicate_date_check(dataset) 
    
    if close_column not in dataset.columns:
        raise MissingColumnsError(f'No column named {close_column} found.')
    
    if not np.isfinite(dataset[close_column]).all():
        warnings.warn("Missing values detected in Close. Cumulative returns will preserve NaN values.")
    
    start_value = dataset[close_column].iloc[0]
    
    if not np.isfinite(start_value):
        raise ValueError(f"start_value must be finite, got {start_value}")
    
    if start_value <= 0:
        raise ValueError(f'Value must be positive/valid : {start_value}')
    
    dataset['Cumulative_Return'] = (dataset[close_column] / start_value) - 1 # vectorization 
    
    return dataset

# %%
round_float(daily_cumulative_return(df).head(),4)

# %% [markdown]
# *The visualization of Cumulative Return against Close helps:*
# 
# - Assess long-term stock performance.
# - Identify growth and decline periods.
# - Observe the effect of compounding.
# - Measure total wealth creation over time.

# %%
mean_close = df['Close'].mean()

plt.figure(figsize=(12,8))



plt.subplot(2,1,1)
plt.plot(df['Date'],df['Close'] ,label="Close Price")
plt.title('Close Price Over Time')
plt.xlabel('TimeLine')
plt.ylabel('Close Price')
plt.axhline(mean_close, color='red', linestyle='--', alpha=0.6)

plt.legend()
plt.grid(alpha = 1)

plt.subplot(2,1,2)
plt.plot(df['Date'],df['Cumulative_Return'],label = 'Cumulative Return')
plt.title('Cumulative Return Over Time')
plt.xlabel('TimeLine')
plt.ylabel('Cumulative Return')
plt.legend()
plt.grid(alpha = 1)
plt.axhline(0, color='red', linestyle='--', alpha=0.6)

plt.subplots_adjust(
    hspace=0.3,
    top=0.90
)
plt.suptitle('Close Price and Cumulative Return Comparison')
#plt.savefig(Save_Image_path / 'Close Price and Cumulative Return Comparison.png')
plt.show()



# %% [markdown]
# *Interpretation*:
# 
# - Positive cumulative return indicates overall growth during the analysis period.
# - Negative cumulative return indicates an overall decline during the analysis period.
# - An upward trend indicates positive cumulative growth.
# - A downward trend indicates overall losses.
# 
# *Financial Interpretation*:
# 
# Cumulative return represents the total gain or loss achieved by an investor over the entire holding period and demonstrates how much an initial investment would have grown or declined.

# %%
cumulative_return(df)

# %% [markdown]
# **Compound Annual Growth Rate (CAGR)**: is the mean annual growth rate of an investment over a specified period longer than one year. It represents one of the smoothest ways to calculate and determine returns for anything that can rise or fall in value over time, assuming profits are reinvested at the end of each period.

# %%
def cagr(
    dataset: pd.DataFrame,
    close_column: str = 'Close',
    date_column: str = 'Date'
) -> float:
    """Calculates Compound Annual Growth Rate(CAGR) using "Close" values arranged in monotonically increasing order.

    Args:
        dataset (pd.DataFrame): a pandas dataframe of OHLCV stock.
        close_column (str): 
        date_column (str): 

    Raises:
        MissingColumnsError: raises if 'Close' column is missing
        TypeError: raises if period arg is invalid
        ValueError: if period ,starting value or ending value are less than or equal 0
        ValueError: if start value or end value is not finite numbers 

    Returns:
        float:  returns the Compound Annual Growth of the dataset using "Close"
    """
    validate_dataframe(dataset)
    
    if date_column not in dataset.columns:
        raise MissingColumnsError(f'No column named {date_column} found!')
    
    convert_date(dataset,date_column = date_column)
    
    duplicate_date_check(dataset, date_column=date_column)
    
    if not check_monotonic(dataset):
        dataset = make_monotonic_increasing(dataset).reset_index(drop=True)
        
    if close_column not in dataset.columns:
        raise MissingColumnsError(f"{close_column} column is missing from the dataframe")
    
    end_date = dataset[date_column].max()
    
    start_date = dataset[date_column].min()
    
    period = (end_date - start_date).days / 365.25 # 365.25 because the date column may contain leap year
    
    if not np.isfinite(period) or period <=0:
        raise ValueError(f"Period must be positive and finite, got {period}")

    start_value = dataset[close_column].iloc[0]
    
    end_value = dataset[close_column].iloc[-1]
    
    # checks for if the value is nan , +inf or -inf
    if not np.isfinite(start_value):
        raise ValueError(f"start value must be finite, got {type(start_value)}")
    
    if start_value <= 0:
        raise ValueError(f'Start Value must be positive/valid : {start_value}')   
    
    if not np.isfinite(end_value): 
        raise ValueError(f"end value must be finite, got {type(end_value)}")

    if end_value <= 0:
        raise ValueError(f'End Value must be positive/valid : {end_value}')

    return np.power((end_value / start_value), 1 / period) - 1

# %% [markdown]
# CAGR considers only the beginning and ending values. It ignores volatility and the path taken between them.

# %%
cagr(df) * 100

# %% [markdown]
# *Interpretation*
# 
# - Higher CAGR indicates stronger long-term growth than a chosen benchmark.
# - Lower CAGR indicates slower growth than a chosen benchmark.
# - Negative CAGR indicates annualized decline than a chosen benchmark.
# 
# *Financial* *Interpretation*
# 
# Unlike cumulative return, which measures total growth, CAGR provides an annualized growth rate, allowing performance comparisons across investments with different holding periods.

# %%
def volatility(
    dataset: pd.DataFrame,
    date_column: str = 'Date',
    close_column: str = 'Close'
) -> float :
    """Calculates daily volatility of daily returns

    Args:
        dataset: A pandas DataFrame containing stock data.
        close_column: Name of the column containing closing prices.Defaults to "Close"

    Raises:
        MissingColumnsError: raises if 'Column' is missing

    Returns:
        float: volatility float value of the daily returns
    """
    validate_dataframe(dataset)
    
    convert_date(dataset,date_column = date_column)
    
    duplicate_date_check(dataset)
    
    if close_column not in dataset.columns:
        raise MissingColumnsError(f'"{close_column} column is missing from the dataframe"')
    
    if not check_monotonic(dataset):
        dataset = make_monotonic_increasing(dataset).reset_index(drop=True)
        
    returns = dataset[close_column].pct_change(fill_method=None)
    
    volatility = returns.std() 
    
    return volatility

# %%
volatility(df)

# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%


# %%



