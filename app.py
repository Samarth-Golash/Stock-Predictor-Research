import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    log_loss,
    brier_score_loss
)


# ============================================================
# 1. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Stock Predictor Research",
    page_icon="📈",
    layout="wide"
)

st.title("Stock Predictor — Research Edition")
st.caption(
    "Machine-learning research dashboard | "
    "Historical data, technical analysis and statistical evaluation"
)

st.warning(
    "Educational research tool only. Predictions are uncertain estimates, "
    "not investment recommendations or instructions to trade."
)


# ============================================================
# 2. DATA SETTINGS
# ============================================================

INTERVAL_SETTINGS = {
    "Daily": {
        "interval": "1d",
        "period": "5y"
    },
    "1 Hour": {
        "interval": "1h",
        "period": "730d"
    },
    "15 Minutes": {
        "interval": "15m",
        "period": "60d"
    },
    "5 Minutes": {
        "interval": "5m",
        "period": "60d"
    },
    "1 Minute": {
        "interval": "1m",
        "period": "7d"
    }
}


# ============================================================
# 3. DOWNLOAD MARKET DATA
# ============================================================

@st.cache_data(ttl=300, show_spinner=False)
def download_data(ticker, interval, period):

    stock = yf.Ticker(ticker)

    data = stock.history(
        period=period,
        interval=interval,
        auto_adjust=True,
        actions=False
    )

    if data.empty:
        raise ValueError(
            "No market data was returned. Check the ticker and interval."
        )

    # Handle possible MultiIndex columns.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data.columns = [
        str(column).title() for column in data.columns
    ]

    required_columns = [
        "Open", "High", "Low", "Close", "Volume"
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Market data is missing columns: {missing}"
        )

    data = data[required_columns].copy()

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    data = data.dropna(subset=["Open", "High", "Low", "Close"])

    data = data[data["Close"] > 0]

    if len(data) < 250:
        raise ValueError(
            "There is not enough historical data for reliable "
            "feature calculation and walk-forward validation. "
            "Try a longer timeframe."
        )

    return data


# ============================================================
# 4. TECHNICAL INDICATORS
# ============================================================

def calculate_rsi(series, period=14):

    delta = series.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    average_gain = gains.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    average_loss = losses.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    relative_strength = (
        average_gain / average_loss.replace(0, np.nan)
    )

    return 100 - (100 / (1 + relative_strength))


def calculate_atr(data, period=14):

    high = data["High"]
    low = data["Low"]
    close = data["Close"]

    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    return true_range.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()


# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

def create_features(data):

    df = data.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    features = pd.DataFrame(index=df.index)

    # --------------------------------------------------------
    # RETURNS AND MOMENTUM
    # --------------------------------------------------------

    for period in [1, 2, 3, 5, 10, 20, 50]:

        features[f"Return_{period}"] = (
            close.pct_change(period)
        )

    # --------------------------------------------------------
    # VOLATILITY
    # --------------------------------------------------------

    daily_return = close.pct_change()

    for period in [5, 10, 20, 50]:

        features[f"Volatility_{period}"] = (
            daily_return.rolling(period).std()
        )

    # --------------------------------------------------------
    # MOVING AVERAGES
    # --------------------------------------------------------

    for period in [10, 20, 50, 100, 200]:

        moving_average = close.rolling(period).mean()

        features[f"SMA_{period}_Distance"] = (
            close / moving_average - 1
        )

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()

    features["EMA_12_Distance"] = close / ema_12 - 1
    features["EMA_26_Distance"] = close / ema_26 - 1

    # --------------------------------------------------------
    # RSI
    # --------------------------------------------------------

    features["RSI_14"] = calculate_rsi(close, 14)

    # --------------------------------------------------------
    # MACD
    # --------------------------------------------------------

    macd = ema_12 - ema_26

    signal = macd.ewm(
        span=9,
        adjust=False
    ).mean()

    features["MACD_Normalised"] = (
        macd / close
    )

    features["MACD_Signal_Normalised"] = (
        signal / close
    )

    features["MACD_Histogram"] = (
        (macd - signal) / close
    )

    # --------------------------------------------------------
    # BOLLINGER BANDS
    # --------------------------------------------------------

    middle_band = close.rolling(20).mean()
    standard_deviation = close.rolling(20).std()

    upper_band = middle_band + 2 * standard_deviation
    lower_band = middle_band - 2 * standard_deviation

    features["BB_Position"] = (
        (close - lower_band) /
        (upper_band - lower_band).replace(0, np.nan)
    )

    features["BB_Width"] = (
        (upper_band - lower_band) / middle_band
    )

    # --------------------------------------------------------
    # STOCHASTIC OSCILLATOR
    # --------------------------------------------------------

    lowest_low = low.rolling(14).min()
    highest_high = high.rolling(14).max()

    features["Stochastic_K"] = (
        100 * (close - lowest_low) /
        (highest_high - lowest_low).replace(0, np.nan)
    )

    # --------------------------------------------------------
    # ATR AND PRICE RANGE
    # --------------------------------------------------------

    atr = calculate_atr(df)

    features["ATR_Percentage"] = atr / close

    features["Daily_Range"] = (
        (high - low) / close
    )

    # --------------------------------------------------------
    # VOLUME ANALYSIS
    # --------------------------------------------------------

    average_volume = volume.rolling(20).mean()

    features["Volume_Ratio"] = (
        volume / average_volume.replace(0, np.nan)
    )

    features["Volume_Change"] = volume.pct_change()

    # On Balance Volume
    direction = np.sign(close.diff())

    obv = (direction * volume).fillna(0).cumsum()

    features["OBV_Momentum"] = (
        obv.pct_change(10)
    )

    # Rolling VWAP-style price distance
    rolling_price_volume = (
        close * volume
    ).rolling(20).sum()

    rolling_volume = volume.rolling(20).sum()

    rolling_vwap = (
        rolling_price_volume /
        rolling_volume.replace(0, np.nan)
    )

    features["VWAP_Distance"] = (
        close / rolling_vwap - 1
    )

    # --------------------------------------------------------
    # CANDLE STRUCTURE
    # --------------------------------------------------------

    features["Candle_Body"] = (
        (df["Close"] - df["Open"]) / close
    )

    features["Upper_Wick"] = (
        (high - df[["Open", "Close"]].max(axis=1)) / close
    )

    features["Lower_Wick"] = (
        (df[["Open", "Close"]].min(axis=1) - low) / close
    )

    features["Close_Position"] = (
        (close - low) /
        (high - low).replace(0, np.nan)
    )

    # --------------------------------------------------------
    # TREND AND PRICE POSITION
    # --------------------------------------------------------

    features["High_20_Distance"] = (
        close / high.rolling(20).max() - 1
    )

    features["Low_20_Distance"] = (
        close / low.rolling(20).min() - 1
    )

    # --------------------------------------------------------
    # TIME FEATURES
    # --------------------------------------------------------

    if isinstance(df.index, pd.DatetimeIndex):

        features["Day_Of_Week"] = df.index.dayofweek

        features["Month"] = df.index.month

        features["Hour"] = df.index.hour

    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return features


# ============================================================
# 6. MODEL DEFINITIONS
# ============================================================

def create_models():

    models = {

        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                C=0.5
            ))
        ]),

        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=300,
                max_depth=7,
                min_samples_leaf=10,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1
            ))
        ]),

        "Extra Trees": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesClassifier(
                n_estimators=300,
                max_depth=7,
                min_samples_leaf=10,
                max_features="sqrt",
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ))
        ]),

        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.05,
                max_leaf_nodes=15,
                l2_regularization=2.0,
                random_state=42
            ))
        ])
    }

    return models


# ============================================================
# 7. WALK-FORWARD VALIDATION
# ============================================================

def safe_auc(y_true, probabilities):

    if len(np.unique(y_true)) < 2:
        return np.nan

    return roc_auc_score(
        y_true,
        probabilities
    )


def evaluate_models(X, y, horizon):

    models = create_models()

    splitter = TimeSeriesSplit(
        n_splits=5,
        gap=horizon
    )

    results = []

    fold_predictions = {
        name: [] for name in models
    }

    fold_actuals = []

    for fold_number, (train_index, test_index) in enumerate(
        splitter.split(X),
        start=1
    ):

        X_train = X.iloc[train_index]
        X_test = X.iloc[test_index]

        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]

        fold_actuals.extend(y_test.tolist())

        probabilities = []

        for name, model in models.items():

            fitted_model = clone(model)

            fitted_model.fit(
                X_train,
                y_train
            )

            prediction = fitted_model.predict_proba(
                X_test
            )[:, 1]

            fold_predictions[name].extend(
                prediction.tolist()
            )

            probabilities.append(prediction)

        ensemble_probability = np.mean(
            probabilities,
            axis=0
        )

        majority_class = int(
            y_train.mean() >= 0.5
        )

        baseline_prediction = np.full(
            len(y_test),
            majority_class
        )

        baseline_accuracy = accuracy_score(
            y_test,
            baseline_prediction
        )

        results.append({
            "Fold": fold_number,
            "Ensemble Accuracy": accuracy_score(
                y_test,
                ensemble_probability >= 0.5
            ),
            "Ensemble Balanced Accuracy": balanced_accuracy_score(
                y_test,
                ensemble_probability >= 0.5
            ),
            "Ensemble ROC AUC": safe_auc(
                y_test,
                ensemble_probability
            ),
            "Ensemble Log Loss": log_loss(
                y_test,
                np.clip(ensemble_probability, 0.0001, 0.9999),
                labels=[0, 1]
            ),
            "Baseline Accuracy": baseline_accuracy
        })

    actuals = np.array(fold_actuals)

    model_metrics = []

    for name, probabilities in fold_predictions.items():

        probabilities = np.array(probabilities)

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        model_metrics.append({
            "Model": name,
            "Accuracy": accuracy_score(
                actuals,
                predictions
            ),
            "Balanced Accuracy": balanced_accuracy_score(
                actuals,
                predictions
            ),
            "ROC AUC": safe_auc(
                actuals,
                probabilities
            ),
            "Log Loss": log_loss(
                actuals,
                np.clip(probabilities, 0.0001, 0.9999),
                labels=[0, 1]
            ),
            "Brier Score": brier_score_loss(
                actuals,
                probabilities
            )
        })

    ensemble_probabilities = np.mean(
        np.column_stack([
            np.array(values)
            for values in fold_predictions.values()
        ]),
        axis=1
    )

    ensemble_metrics = {
        "Accuracy": accuracy_score(
            actuals,
            ensemble_probabilities >= 0.5
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            actuals,
            ensemble_probabilities >= 0.5
        ),
        "ROC AUC": safe_auc(
            actuals,
            ensemble_probabilities
        ),
        "Log Loss": log_loss(
            actuals,
            np.clip(ensemble_probabilities, 0.0001, 0.9999),
            labels=[0, 1]
        ),
        "Brier Score": brier_score_loss(
            actuals,
            ensemble_probabilities
        )
    }

    return (
        pd.DataFrame(model_metrics),
        pd.DataFrame(results),
        ensemble_metrics
    )


# ============================================================
# 8. FINAL MODEL TRAINING
# ============================================================

def train_final_models(X, y):

    models = create_models()
    fitted_models = {}

    for name, model in models.items():

        fitted_model = clone(model)

        fitted_model.fit(
            X,
            y
        )

        fitted_models[name] = fitted_model

    return fitted_models


def predict_latest(fitted_models, latest_features):

    probabilities = {}

    for name, model in fitted_models.items():

        probability = model.predict_proba(
            latest_features
        )[0, 1]

        probabilities[name] = float(probability)

    ensemble_probability = float(
        np.mean(list(probabilities.values()))
    )

    return probabilities, ensemble_probability


# ============================================================
# 9. RISK ANALYSIS
# ============================================================

def calculate_risk_metrics(data, timeframe):

    close = data["Close"]
    returns = close.pct_change().dropna()

    periods_per_year = {
        "Daily": 252,
        "1 Hour": 252 * 6.5,
        "15 Minutes": 252 * 26,
        "5 Minutes": 252 * 78,
        "1 Minute": 252 * 390
    }

    annualisation_factor = periods_per_year[timeframe]

    rolling_peak = close.cummax()
    drawdown = close / rolling_peak - 1

    volatility_20 = (
        returns.tail(20).std() *
        np.sqrt(annualisation_factor)
    )

    volatility_50 = (
        returns.tail(50).std() *
        np.sqrt(annualisation_factor)
    )

    worst_return = returns.tail(50).min()
    maximum_drawdown = drawdown.min()

    average_true_range = calculate_atr(data).iloc[-1]
    atr_percentage = average_true_range / close.iloc[-1]

    return {
        "20-period annualised volatility": volatility_20,
        "50-period annualised volatility": volatility_50,
        "Worst period return (last 50)": worst_return,
        "Historical maximum drawdown": maximum_drawdown,
        "ATR as percentage of price": atr_percentage
    }


# ============================================================
# 10. PRICE CHART
# ============================================================

def create_price_chart(data):

    figure = go.Figure()

    figure.add_trace(
        go.Candlestick(
            x=data.index,
            open=data["Open"],
            high=data["High"],
            low=data["Low"],
            close=data["Close"],
            name="Price"
        )
    )

    figure.add_trace(
        go.Scatter(
            x=data.index,
            y=data["Close"].rolling(20).mean(),
            name="20-period SMA"
        )
    )

    figure.add_trace(
        go.Scatter(
            x=data.index,
            y=data["Close"].rolling(50).mean(),
            name="50-period SMA"
        )
    )

    figure.update_layout(
        title="Historical Price Chart",
        xaxis_title="Date",
        yaxis_title="Adjusted Price",
        height=550,
        xaxis_rangeslider_visible=False
    )

    return figure


# ============================================================
# 11. USER INPUTS
# ============================================================

with st.sidebar:

    st.header("Analysis Settings")

    ticker = st.text_input(
        "Stock ticker",
        value="AAPL",
        help="Examples: AAPL, MSFT, NVDA, RELIANCE.NS, TCS.NS"
    ).strip().upper()

    timeframe = st.selectbox(
        "Timeframe",
        list(INTERVAL_SETTINGS.keys()),
        index=0
    )

    horizon = st.slider(
        "Prediction horizon (number of bars)",
        min_value=1,
        max_value=20,
        value=5
    )

    st.caption(
        "For daily data, 5 bars means 5 trading sessions. "
        "For intraday data, bars refer to the selected interval."
    )

    run_analysis = st.button(
        "Run full analysis",
        type="primary",
        use_container_width=True
    )


# ============================================================
# 12. MAIN APPLICATION
# ============================================================

if run_analysis:

    if not ticker:

        st.error("Enter a valid ticker symbol.")

        st.stop()

    settings = INTERVAL_SETTINGS[timeframe]

    try:

        with st.spinner("Downloading market data..."):

            data = download_data(
                ticker,
                settings["interval"],
                settings["period"]
            )

        st.success(
            f"Downloaded {len(data):,} historical observations."
        )

        st.caption(
            f"Latest observation returned: "
            f"{data.index[-1]}"
        )

        # ----------------------------------------------------
        # PRICE INFORMATION
        # ----------------------------------------------------

        latest_price = float(
            data["Close"].iloc[-1]
        )

        previous_price = float(
            data["Close"].iloc[-2]
        )

        price_change = (
            latest_price / previous_price - 1
        ) * 100

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Latest available price",
            f"{latest_price:,.2f}"
        )

        col2.metric(
            "Previous-bar change",
            f"{price_change:.2f}%"
        )

        col3.metric(
            "Historical observations",
            f"{len(data):,}"
        )

        st.plotly_chart(
            create_price_chart(data),
            use_container_width=True
        )

        # ----------------------------------------------------
        # FEATURE ENGINEERING
        # ----------------------------------------------------

        with st.spinner("Calculating technical indicators..."):

            features = create_features(data)

            future_close = data["Close"].shift(-horizon)

            target = (
                future_close > data["Close"]
            ).astype(float)

            target.iloc[-horizon:] = np.nan

            dataset = features.copy()

            dataset["Target"] = target

            dataset = dataset.replace(
                [np.inf, -np.inf],
                np.nan
            )

            # Keep only observations with known labels.
            labelled_data = dataset.dropna(
                subset=["Target"]
            )

            # Remove rows where all feature values are missing.
            labelled_data = labelled_data.dropna(
                how="all",
                subset=features.columns
            )

            X = labelled_data[features.columns]
            y = labelled_data["Target"].astype(int)

            # Latest feature row is used for the current estimate.
            latest_features = features.dropna(
                how="all"
            ).iloc[[-1]]

            # Remove completely empty columns.
            usable_columns = [
                column for column in X.columns
                if X[column].notna().sum() > 0
                and latest_features[column].notna().any()
            ]

            X = X[usable_columns]
            latest_features = latest_features[usable_columns]

            if len(X) < 350:

                st.error(
                    "Not enough labelled observations after feature "
                    "calculation. Try daily data or a longer history."
                )

                st.stop()

            if y.nunique() < 2:

                st.error(
                    "The training dataset contains only one target class. "
                    "The models cannot be trained."
                )

                st.stop()

        # ----------------------------------------------------
        # WALK-FORWARD EVALUATION
        # ----------------------------------------------------

        st.header("Model validation")

        with st.spinner(
            "Running five-fold walk-forward validation..."
        ):

            model_results, fold_results, ensemble_metrics = (
                evaluate_models(
                    X,
                    y,
                    horizon
                )
            )

        st.subheader("Out-of-sample model performance")

        st.caption(
            "These results are calculated on chronological validation "
            "folds. They are historical test results, not a guarantee "
            "of future performance."
        )

        st.dataframe(
            model_results.style.format({
                "Accuracy": "{:.2%}",
                "Balanced Accuracy": "{:.2%}",
                "ROC AUC": "{:.3f}",
                "Log Loss": "{:.4f}",
                "Brier Score": "{:.4f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Ensemble validation")

        metric_columns = st.columns(5)

        metric_columns[0].metric(
            "Accuracy",
            f"{ensemble_metrics['Accuracy']:.2%}"
        )

        metric_columns[1].metric(
            "Balanced accuracy",
            f"{ensemble_metrics['Balanced Accuracy']:.2%}"
        )

        metric_columns[2].metric(
            "ROC AUC",
            f"{ensemble_metrics['ROC AUC']:.3f}"
            if not np.isnan(ensemble_metrics["ROC AUC"])
            else "N/A"
        )

        metric_columns[3].metric(
            "Log loss",
            f"{ensemble_metrics['Log Loss']:.4f}"
        )

        metric_columns[4].metric(
            "Brier score",
            f"{ensemble_metrics['Brier Score']:.4f}"
        )

        st.subheader("Fold-by-fold results")

        st.dataframe(
            fold_results.style.format({
                "Ensemble Accuracy": "{:.2%}",
                "Ensemble Balanced Accuracy": "{:.2%}",
                "Ensemble ROC AUC": "{:.3f}",
                "Ensemble Log Loss": "{:.4f}",
                "Baseline Accuracy": "{:.2%}"
            }),
            use_container_width=True,
            hide_index=True
        )

        average_baseline = fold_results[
            "Baseline Accuracy"
        ].mean()

        average_ensemble_accuracy = fold_results[
            "Ensemble Accuracy"
        ].mean()

        if average_ensemble_accuracy > average_baseline:

            st.info(
                "The ensemble's average fold accuracy exceeded the "
                "majority-class baseline in this validation run. "
                "This alone does not establish a reliable predictive edge."
            )

        else:

            st.warning(
                "The ensemble did not beat the majority-class baseline "
                "on average in this validation run."
            )

        # ----------------------------------------------------
        # TRAIN FINAL MODELS
        # ----------------------------------------------------

        st.header("Latest model estimate")

        with st.spinner("Training final models on labelled history..."):

            fitted_models = train_final_models(
                X,
                y
            )

            individual_probabilities, ensemble_probability = (
                predict_latest(
                    fitted_models,
                    latest_features
                )
            )

        st.metric(
            f"Estimated probability of a positive return "
            f"over the next {horizon} bar(s)",
            f"{ensemble_probability:.2%}"
        )

        st.caption(
            "This is the equal-weight average of four model probabilities. "
            "It is not necessarily a calibrated probability."
        )

        probability_data = pd.DataFrame({
            "Model": list(individual_probabilities.keys()),
            "Estimated probability": list(
                individual_probabilities.values()
            )
        })

        probability_data["Estimated probability"] *= 100

        st.bar_chart(
            probability_data.set_index("Model")
        )

        # ----------------------------------------------------
        # RISK ANALYSIS
        # ----------------------------------------------------

        st.header("Risk analysis")
        
        risk_metrics = calculate_risk_metrics(data, timeframe)
        risk_data = pd.DataFrame(
            list(risk_metrics.items()),
            columns=["Metric", "Value"]
        )

        st.dataframe(
            risk_data.style.format({
                "Value": "{:.2%}"
            }),
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # LATEST TECHNICAL INDICATORS
        # ----------------------------------------------------

        st.header("Latest technical indicators")

        latest_indicators = features.iloc[-1]

        indicator_data = pd.DataFrame({
            "Indicator": latest_indicators.index,
            "Latest value": latest_indicators.values
        })

        st.dataframe(
            indicator_data,
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # DOWNLOAD RESULTS
        # ----------------------------------------------------

        st.header("Export analysis")

        prediction_export = pd.DataFrame({
            "Model": list(individual_probabilities.keys()),
            "Probability_Positive_Return": list(
                individual_probabilities.values()
            )
        })

        prediction_export.loc[len(prediction_export)] = [
            "Equal-weight ensemble",
            ensemble_probability
        ]

        st.download_button(
            "Download model estimates CSV",
            data=prediction_export.to_csv(index=False),
            file_name=f"{ticker}_model_estimates.csv",
            mime="text/csv"
        )

        st.download_button(
            "Download validation results CSV",
            data=model_results.to_csv(index=False),
            file_name=f"{ticker}_validation_results.csv",
            mime="text/csv"
        )

        st.download_button(
            "Download historical data CSV",
            data=data.to_csv(),
            file_name=f"{ticker}_historical_data.csv",
            mime="text/csv"
        )

        st.success("Analysis completed.")

    except Exception as error:

        st.error(
            f"Analysis could not be completed: {error}"
        )

        st.info(
            "Check the ticker symbol, internet connection and selected "
            "timeframe. Some exchanges and intraday intervals have "
            "limited historical data availability."
        )


else:

    st.info(
        "Enter a ticker and select your analysis settings in the sidebar, "
        "then click Run full analysis."
    )

    st.markdown("""
    ### Included features

    - US and Indian stock ticker support
    - Daily and intraday historical data
    - Technical indicators and momentum features
    - Logistic Regression
    - Random Forest
    - Extra Trees
    - Gradient Boosting
    - Equal-weight ensemble estimate
    - Five-fold walk-forward validation
    - Accuracy, balanced accuracy, ROC AUC, log loss and Brier score
    - Volatility, drawdown and ATR-based risk analysis
    - CSV exports
    """)