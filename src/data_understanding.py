# %%
import time
import pandas as pd
import yfinance as yf
from pathlib import Path
from typing import Literal
from pandas.errors import EmptyDataError

# %%
PROJECT_ROOT = Path.cwd().parent

nasdaq_csv = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "nasdaq_screener_1793773127340.csv"
)

nasdaq_df = pd.read_csv(
    nasdaq_csv
)

# %%
nasdaq_df.groupby(
    ["Symbol", "Name", "Sector"],
    dropna=True,
).size().reset_index()

# %%


# %%
sector_type = set()

for st in nasdaq_df["Sector"]:
    if isinstance(st, str):
        sector_type.add(st.strip())

# %%
nasdaq_df.groupby("Sector").sample(n=1)

# %%
def get_sector_files(period: str, interval: str) -> None | int:
    
    """Extracts sector wise datasets from specified interval and period with proper naming

    Returns:
        _type_: saves csv's in the folder created else returns None
    """

    count = 0  # for keeping account of data collected

        # new folder for sector wise data
        # updated with pathlib
    full_path: Path = (
            PROJECT_ROOT
            / 'data'
            / 'raw'
            / 'yahoo_finance'
            / 'sector_wise_csvs'
            ) 

    # to make directory named 'sector_wise_csv'
    full_path.mkdir(parents=True, exist_ok=True)

    # obtaining random sample 'Sector' wise to analyze data
    df = nasdaq_df.groupby("Sector").sample(n=1)

    # Process each selected company
    for _, row in df.iterrows():
        # Extract company info
        target_name = row["Name"]
        target_sector = row["Sector"]
        ticker = row["Symbol"]

        # validate ticker
        if not isinstance(ticker, str) or not ticker.strip():
            print(f"Invalid ticker for {target_sector}")
            continue

        # generate file names
        file_name = f"{target_name}_{target_sector}_data_file.csv".replace(" ", "_")

        # joining and storing the data files in full_path with respective names
        ## updated with pathlib
        sector_path = full_path / file_name

        time.sleep(2)

        data = yf.download(
            ticker, period=period, interval=interval, auto_adjust=True
        )

        if data is None or data.empty:
            print("Data is not available")
            continue

        # saving the obtained data to csv
        data.to_csv(sector_path, mode="x")
        print(f"Data file named {file_name} has been saved !")
        count += 1

    return count


# %%
def get_data_file(
    ticker: str, period: str, interval: str, f_name: str, mode: Literal['w','x','a']  = 'x'
) -> pd.DataFrame:
    """Downloads historical stock data from Yahoo Finance and saves it as a CSV file.The mode can be changed as suitable

    Args:
        ticker (str): Company Ticker
        period (str): historical data period to be extracted
        interval (str): interval between two dates
        f_name (str): File Name
        mode (str): writing mode, by default 'x'
        
    Returns:
        pd.DataFrame | None: saves dataframe in the specified path
    """


    full_path: Path = (
        PROJECT_ROOT
        / 'data'
        / 'raw'
        / 'yahoo_finance'
        
    ) 
    
    # create a file inside "full_path"
    full_path.mkdir(parents=True, exist_ok=True)

    # naming structure of individual files
    file_name = f"{f_name}_stock_data.csv".replace(" ", "_")

    # csv file to be saved in raw subfolder in data folder
    ## updated with pathlib
    raw_path = full_path / file_name

    time.sleep(2)  # precaution to avoid rate limiter by yf.download
    data = yf.download(ticker, period=period, interval=interval, auto_adjust=True)

    if data is None or data.empty:
        print("No data was found in ")
        raise EmptyDataError(f"The '{data}' dataset downloaded is empty")

    data.to_csv(
        raw_path, mode= mode
    ) 
    print(f"Data file named {file_name} has been saved !")

    return data

# %%
# extracting ticker symbols from the nasdaq csv file (this is not historical dataset and only be used for reference and tickers)
# converted into helper function

def get_tickers(
    dataset: pd.DataFrame
    )-> list:

    ticker_list = []
    for sym in dataset["Symbol"]:
        if isinstance(sym, str) and sym.strip():
            ticker_list.append(sym.strip())
            
    return ticker_list

# %%
# extracting ticker symbols from the nasdaq csv file (this is not historical dataset and only be used for reference and tickers)
# converted to helper function
def get_names(
    dataset: pd.DataFrame
) -> list:
    
    if dataset.empty:
        raise EmptyDataError(f'The {dataset} provided is empty')
    
    name_list = []
    
    for sym,name in zip(dataset['Symbol'],dataset['Name']):
        if isinstance(sym,str) and sym.strip():
            name_list.append(name)
    
    return name_list

# %%
def download_datasets(
    num: int
):
    """Downloads the specified number of datasets and saves by calling "get_data_file"

    Args:
        num (int): an integer specifying the number of datasets to be downloaded
    """
    ticker = get_tickers(nasdaq_df)
    filename = get_names(nasdaq_df)
    
    for i in range(num):
        target_ticker = ticker[i]
        target_filename = filename[i]

        try:
            get_data_file(target_ticker, "5y", "1d", target_filename)
            
        except Exception as e:
            
            print(f"Failed to download {target_ticker}: {e}")

# %%
# run this only when needed
"""get_sector_files("5y", "1d")"""
"""download_datasets(20)"""


