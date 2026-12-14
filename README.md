# Quantitative Stock Analysis

---
- [Quantitative Stock Analysis](#quantitative-stock-analysis)
  - [Quick overview](#quick-overview)
- [Overview](#overview)
  - [The data](#the-data)
  - [What I looked at](#what-i-looked-at)
  - [What I found](#what-i-found)
    - [1. Price and moving averages](#1-price-and-moving-averages)
    - [2. Golden Cross and Death Cross](#2-golden-cross-and-death-cross)
    - [3. Relative volume](#3-relative-volume)
    - [4. Daily returns against relative volume](#4-daily-returns-against-relative-volume)
    - [5. Maximum drawdown](#5-maximum-drawdown)
    - [6. Are the returns normal?](#6-are-the-returns-normal)
    - [7. Rolling volatility](#7-rolling-volatility)
  - [Project structure](#project-structure)
  - [How to run it](#how-to-run-it)
  - [What I plan to do next](#what-i-plan-to-do-next)
  - [Limitations](#limitations)
---

## Quick overview

- I collected **32 stock datasets** from Yahoo Finance with the goal to apply machine learning algorithms .
- So far I have analyzed **one stock** in full, about five years of daily data (late 2021 to late 2026). Every chart and number below is for that one stock, not all 32.
- The calculations are written as functions that take a DataFrame,or specific columns which are optional or can be given as custom name so the same code can be run on any of the other datasets.
- This is a learning project. It is not investment advice.
  
---

# Overview

I use Python to study historical stock data (Open, High, Low, Close, Volume) and answer simple questions. How did the price move? When was trading unusually heavy? How much could an investor have lost at the worst point?

This repo started as "Stock Price Prediction - LSTM" as a tutorial followed on youtube. While working on it I moved to understanding the data first, so it is now an analysis project.

---

## The data

- **Tickers:** I downloaded the Nasdaq stock screener ([nasdaq.com/market-activity/stocks/screener](https://www.nasdaq.com/market-activity/stocks/screener)) as a CSV and used it to get ticker symbols and company names.
- **Prices:** I downloaded daily OHLCV data with the `yfinance` library.
- **The 32 datasets:** 12 stocks picked at random across sectors, plus the first 20 tickers from the Nasdaq list.
- **Cleaning:** every file goes through a validation step first. It checks the required columns and data types, converts dates, and looks for missing and duplicate values. The cleaned files are saved separately from the raw ones.

The data files are not in this repo. To get them, run the data understanding notebook.

---

## What I looked at

1. Price trends with 20, 50 and 200 day moving averages
2. Golden Cross and Death Cross
3. Relative volume (RVOL), which is a day's volume compared with its 20 day average
4. Daily log returns against relative volume
5. Maximum drawdown
6. How normal the returns are (Q-Q plot)
7. Rolling volatility (30, 60 and 365 days)

---

## What I found

All of this describes the past of one stock. It says nothing about what the price will do next.

### 1. Price and moving averages

![Closing price with MA20, MA50 and MA200](outputs/visualization/selected_charts/moving_averages.png)

The price went up and down a lot. It fell close to 100 in late 2023 and again in early 2025. Then it climbed hard in 2026 and passed 180. At the end of the data, the price is above all three averages and they are lined up MA20 > MA50 > MA200, which is a bullish setup. Moving averages lag the price, so they show what already happened.

### 2. Golden Cross and Death Cross

![MA50 and MA200 crossovers](outputs/visualization/selected_charts/crossovers.png)

A Golden Cross is when MA50 crosses above MA200. A Death Cross is when it crosses below. At the end of the data MA50 is above MA200. These signals come late, so I would not use them alone.

### 3. Relative volume

![Relative volume with 1x, 2x and 3x lines](outputs/visualization/selected_charts/relative_volume.png)

RVOL went above 2 on **28 days**, and above 3 on **4 of those days**. These are the days to look at more closely against news or earnings. Volume alone does not tell me if people were buying or selling.

### 4. Daily returns against relative volume

![KDE of daily log return and RVOL](outputs/visualization/selected_charts/returns_rvol_kde.png)

Most days sit near zero return with an RVOL of about 0.7 to 0.9. High volume days are much rarer. This plot shows what a normal day looks like. It does not show cause and effect.

### 5. Maximum drawdown

![Drawdown from previous peaks](outputs/visualization/selected_charts/drawdown.png)

The worst fall from a previous peak was about **38%**, in early 2025. Late 2023 was nearly as deep. By the second half of 2026 the drawdown was back close to zero. Drawdown shows how bad the past was, not how bad the future will be.

### 6. Are the returns normal?

![Q-Q plot of daily log returns](outputs/visualization/selected_charts/qq_plot.png)

The middle of the plot follows the straight line, but both ends bend away. So there are more extreme days than a normal distribution would predict. Risk models that assume normal returns could underestimate big moves.

### 7. Rolling volatility

![30, 60 and 365 day rolling volatility](outputs/visualization/selected_charts/rolling_volatility.png)

The 30 day volatility peaked at about **3.75% in mid-2026**. The long run average is about **1.9%**, so that is nearly double. After the peak it came back down. This is daily volatility, not yearly, and it says nothing about direction.

**NOTE**: Please be aware other visualization were also created which are not mentioned here.

---

## Project structure

| Folder / file | What is in it |
| --- | --- |
| `documents/` | The project plan and the definitions and formulas I have used along with miscellaneous |
| `notebooks/` | `data_understanding`, `data_validation`, `quantitative_analysis`, `exploratory_data_analysis` |
| `src/` | The same code as `.py` files, so notebooks can import it |
| `outputs/visualization/` | Charts saved from the notebooks |
| `selected_charts/` | The charts used in this README |
| `requirements.txt` | Python packages and versions |
| `LICENSE` | License |

---

## How to run it

**1. Get the code**

```bash
git clone https://github.com/aamir-abbas224/Quant-Stock-Analysis.git
cd Quant-Stock-Analysis
```
See [`requirements.txt`](requirements.txt) for the packages and versions.

To install these exact versions, run:

```bash
python -m pip install -r requirements.txt 
```
Or click **Code → Download ZIP** on GitHub and unzip it.

**2. Make a virtual environment**

```bash
python -m venv .venv
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

**3. Install the packages**

```bash
python -m pip install -r requirements.txt
```

**4. Run the notebooks in this order**

1. `data_understanding` reads the Nasdaq CSV and downloads the price data. Download the CSV from the link above first, and fix the file paths if yours are different.
2. `data_validation` checks and cleans the data.
3. `quantitative_analysis` holds the calculations.
4. `exploratory_data_analysis` makes the charts.

Yahoo Finance limits how fast you can download, so the notebook waits between requests. If you hit a rate limit error, wait a few minutes and try again.

---

## What I plan to do next

None of this is done yet.

- Put the data and results into **PostgreSQL** and answer questions with SQL
- Build a **Power BI** dashboard on top of the database
- Try simple models, starting with linear regression as a baseline and logistic regression for up or down tomorrow, with a proper time based train and test split
- For easy viewing,show everything in a **Streamlit** app such as predictions , visualization and analysis metrics. 
- Add `pytest` tests for the main calculations and clean up the code more.
- Analysis of the `current stock` against another stock dataset.

---

## Limitations

This is based on past data and a small set of stocks, and I only studied one of them in depth. Indicators like moving averages and crossovers lag the price, and some of what I describe needs more data or news to be sure. I made this project to learn and for research. It is not financial advice, and past performance does not guarantee future results.
