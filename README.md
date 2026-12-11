# Stock Predictor Research Edition

An educational machine-learning stock analysis application.

## Features

- US and Indian stock tickers
- Daily and intraday historical data
- Technical indicators
- Logistic Regression
- Random Forest
- Extra Trees
- Gradient Boosting
- Equal-weight ensemble
- Walk-forward validation
- Risk analysis
- CSV exports
- Streamlit dashboard

## Installation

Install the dependencies:

pip install -r requirements.txt

## Running the application

streamlit run app.py

## Example tickers

US:
- AAPL
- MSFT
- NVDA
- AMZN
- GOOGL

India:
- RELIANCE.NS
- TCS.NS
- INFY.NS
- HDFCBANK.NS
- ICICIBANK.NS

## Data

Historical data is retrieved through Yahoo Finance using yfinance.

Data availability and delays depend on the exchange, ticker and interval.

## Important

This is an educational research project.

Model probabilities are estimates, not guaranteed forecasts.
Historical validation performance does not guarantee future results.