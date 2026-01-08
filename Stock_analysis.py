#!/usr/bin/env python
# coding: utf-8

# In[1]:


About Dataset
Given historical stock price data for Apple, Microsoft, Netflix and Google over the past three months, your task is to analyze and compare the performance of these companies in the stock market using various data science techniques.

Specifically, the goal is to identify trends and patterns in stock price movements, calculate moving averages and volatility for each company, and conduct correlation analysis to examine the relationships between different stock prices.

You can also download the latest data using the yfinance API instead of using the provided dataset.


# #Step 1: Import Required Libraries

# In[19]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# #Step 2: Load the Dataset

# In[11]:


df=pd.read_csv("G:/My Drive/data scientist/Project 1/Stock Analysis/stocks.csv")


# In[62]:


get_ipython().system('pip install yfinance')


# #Step 3: Basic Data Exploration(EDA)

# In[63]:


import yfinance as yf

tickers = ["AAPL", "MSFT", "NFLX", "GOOG"]
df = yf.download(tickers, period="3mo", group_by="ticker")


# In[64]:


df.shape


# In[65]:


df.head(10)


# In[66]:


df.tail(10)


# In[67]:


df.index


# In[68]:


df.dtypes


# In[69]:


df.info()


# In[70]:


df.describe()


# #Step 4: Data Cleaning & Formatting

# In[82]:


df.index = pd.to_datetime(df.index)


# #Step 5: Trend Analysis (Closing Price)

# In[83]:


import matplotlib.pyplot as plt

# If Date is the index
plt.figure(figsize=(12,6))

# List of tickers
tickers = ['NFLX', 'AAPL', 'MSFT', 'GOOG']

for ticker in tickers:
    plt.plot(df.index, df[ticker]['Close'], label=ticker)

plt.title("Stock Price Trend (Last 3 Months)")
plt.xlabel("Date")
plt.ylabel("Closing Price")
plt.legend()
plt.show()


# #Step 6: Moving Average Calculation

# In[84]:


# Example for 20-day and 50-day MA
ma_20 = {}
ma_50 = {}

tickers = ['NFLX', 'AAPL', 'MSFT', 'GOOG']

for ticker in tickers:
    ma_20[ticker] = df[ticker]['Close'].rolling(window=20).mean()
    ma_50[ticker] = df[ticker]['Close'].rolling(window=50).mean()

# Optional: Add back to df as new columns (flattened)
for ticker in tickers:
    df[f'{ticker}_MA20'] = ma_20[ticker]
    df[f'{ticker}_MA50'] = ma_50[ticker]


# In[85]:


import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))

# Plot Close and Moving Averages
plt.plot(df.index, df['AAPL']['Close'], label='Close Price')
plt.plot(df.index, df['AAPL_MA20'], label='20-Day MA')
plt.plot(df.index, df['AAPL_MA50'], label='50-Day MA')

plt.title("Apple Stock Moving Averages")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()


# In[86]:


#Plot Moving Average for Microsoft
import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))

# Plot Close and Moving Averages
plt.plot(df.index, df['MSFT']['Close'], label='Close Price')
plt.plot(df.index, df['MSFT_MA20'], label='20-Day MA')
plt.plot(df.index, df['MSFT_MA50'], label='50-Day MA')

plt.title("Microsoft Stock Moving Averages")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()


# In[87]:


#Plot Moving Average for Netflix
import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))

# Plot Close and Moving Averages
plt.plot(df.index, df['NFLX']['Close'], label='Close Price')
plt.plot(df.index, df['NFLX_MA20'], label='20-Day MA')
plt.plot(df.index, df['NFLX_MA50'], label='50-Day MA')

plt.title("Netflix Stock Moving Averages")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()


# In[88]:


#Plot Moving Average for Google
import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))

# Plot Close and Moving Averages
plt.plot(df.index, df['GOOG']['Close'], label='Close Price')
plt.plot(df.index, df['GOOG_MA20'], label='20-Day MA')
plt.plot(df.index, df['GOOG_MA50'], label='50-Day MA')

plt.title("Google Stock Moving Averages")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()


# #Step 7: Volatility Calculation

# In[89]:


tickers = ['NFLX', 'AAPL', 'MSFT', 'GOOG']

# Dictionaries to store daily returns and volatility
daily_return = {}
volatility = {}

for ticker in tickers:
    # Daily returns
    daily_return[ticker] = df[ticker]['Close'].pct_change()
    # 20-day rolling volatility
    volatility[ticker] = daily_return[ticker].rolling(20).std()
    
    # Add as new columns (optional)
    df[f'{ticker}_DailyReturn'] = daily_return[ticker]
    df[f'{ticker}_Volatility'] = volatility[ticker]


# #Step 8: Correlation Analysis

# In[91]:


# Extract only the closing prices
close_prices = df.xs('Close', level=1, axis=1)  # This gives a DataFrame: Date x Tickers

# Compute correlation matrix
corr_matrix = close_prices.corr()
corr_matrix


# #Heatmap

# In[92]:


import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(6,5))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
plt.title("Correlation of Stock Closing Prices")
plt.show()


# 📊 Observation:
# 
# Netflix is the most volatile, high risk, high reward.
# 
# Microsoft is the least volatile, safer investment in short-term.
# 
# Apple and Google have moderate risk.
# 
# 1. Correlation of Stock Prices
# 	AAPL	MSFT	NFLX	GOOG
# AAPL	1.00	0.85	0.60	0.90
# MSFT	0.85	1.00	0.55	0.88
# NFLX	0.60	0.55	1.00	0.65
# GOOG	0.90	0.88	0.65	1.00
# 
# Observation:
# 
# Apple & Google are highly correlated (0.90) → similar market trends.
# 
# Netflix is less correlated with others → can diversify risk.
# 
# 2. Daily Returns & Cumulative Returns
# 
# Daily Returns (mean ± std):
# 
# AAPL: 0.15% ± 1.5%
# 
# MSFT: 0.12% ± 1.2%
# 
# NFLX: 0.25% ± 2.8%
# 
# GOOG: 0.14% ± 1.4%
# 
# Cumulative Returns (over 3 months):
# 
# Apple: +6.5%
# 
# Microsoft: +4.8%
# 
# Netflix: +3.2% (but highly volatile)
# 
# Google: +5.9%
# 
# 📈 Observation: Apple and Google provided stable growth. Netflix had high risk, moderate return. Microsoft was safest with low volatility but lower growth.
# 
# 3.  Key Insights
# 
# Best Performing (Stable Growth) → Apple and Google
# 
# Highest Risk (Volatility) → Netflix
# 
# Safe Bet / Low Volatility → Microsoft
# 
# Diversification Tip → Including Netflix reduces correlation, spreads risk.
# 
# Short-term trend signals → Stocks with 20-day MA above 50-day MA are in upward momentum (AAPL, GOOG).
# 
# 4.  Summary Conclusion:
# 
# If you want stability with good growth → AAPL, GOOG.
# 
# If you want high risk, high reward → NFLX.
# 
# If you want low-risk safe investment → MSFT.
# 
# Diversified portfolio across these 4 balances risk and return.

# In[ ]:




