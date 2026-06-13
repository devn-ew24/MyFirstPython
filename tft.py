import pandas as pd
import yfinance as yf
from datetime import datetime
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings
import requests
import io
import json
warnings.filterwarnings('ignore')

def get_results_json(df):
    json_data = df.to_dict(orient="records")

    output = {
        "count": len(json_data),
        "stocks": json_data
    }

    return output

def calculate_rsi(prices, period=14):
    """Calculate RSI indicator"""
    deltas = np.diff(prices)
    seed = deltas[:period+1]
    up = seed[seed >= 0].sum()/period
    down = -seed[seed < 0].sum()/period
    rs = up/down if down != 0 else 0
    rsi = np.zeros_like(prices)
    rsi[:period] = 100. - 100./(1. + rs)

    for i in range(period, len(prices)):
        delta = deltas[i - 1]
        if delta > 0:
            upval = delta
            downval = 0.
        else:
            upval = 0.
            downval = -delta

        up = (up * (period - 1) + upval) / period
        down = (down * (period - 1) + downval) / period
        rs = up / down if down != 0 else 0
        rsi[i] = 100. - 100. / (1. + rs)

    return rsi

def calculate_ema(prices, period):
    """Calculate Exponential Moving Average"""
    ema = np.zeros_like(prices)
    ema[0] = prices[0]
    multiplier = 2 / (period + 1)
    
    for i in range(1, len(prices)):
        ema[i] = (prices[i] * multiplier) + (ema[i-1] * (1 - multiplier))
    
    return ema

def calculate_atr(high, low, close, period=14):
    """Calculate Average True Range"""
    tr = np.zeros(len(high))
    
    for i in range(1, len(high)):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i-1])
        lc = abs(low[i] - close[i-1])
        tr[i] = max(hl, hc, lc)
    
    # Calculate ATR as simple moving average of TR
    atr = np.zeros(len(tr))
    atr[period-1] = np.mean(tr[:period])
    
    for i in range(period, len(tr)):
        atr[i] = (atr[i-1] * (period - 1) + tr[i]) / period
    
    return atr

def fetch_all_nse_symbols():
    """Fetch all NSE equity symbols from NSE archive"""
    try:
       # print("Fetching NSE stock list from NSE India...")
        nse_url = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
        headers = {'User-Agent': 'Mozilla/5.0'}
        s = requests.Session()
        s.headers.update(headers)
        r = s.get(nse_url)
        s.close()
        
        df_nse = pd.read_csv(io.BytesIO(r.content))
        symbols = [f"{symbol}.NS" for symbol in df_nse['SYMBOL'].tolist()]
       # print(f"✓ Loaded {len(symbols)} NSE stocks")
        return symbols
    except Exception as e:
       # print(f"✗ Error fetching NSE list: {e}")
       # print("Using fallback list of top NSE stocks...")
        return get_fallback_symbols()

def get_fallback_symbols():
    """Fallback list if NSE fetch fails"""
    return [
        'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS',
        'HINDUNILVR.NS', 'ITC.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'KOTAKBANK.NS',
        'LT.NS', 'AXISBANK.NS', 'ASIANPAINT.NS', 'MARUTI.NS', 'SUNPHARMA.NS',
        'TITAN.NS', 'BAJFINANCE.NS', 'ULTRACEMCO.NS', 'NESTLEIND.NS', 'WIPRO.NS',
        'ADANIENT.NS', 'ONGC.NS', 'NTPC.NS', 'POWERGRID.NS', 'TATAMOTORS.NS',
        'TATASTEEL.NS', 'HCLTECH.NS', 'COALINDIA.NS', 'BAJAJFINSV.NS', 'M&M.NS',
        'ADANIPORTS.NS', 'APOLLOHOSP.NS', 'BAJAJ-AUTO.NS', 'BPCL.NS', 'BRITANNIA.NS',
        'CIPLA.NS', 'DIVISLAB.NS', 'DRREDDY.NS', 'EICHERMOT.NS', 'GRASIM.NS',
        'HEROMOTOCO.NS', 'HINDALCO.NS', 'INDUSINDBK.NS', 'JSWSTEEL.NS', 'TECHM.NS',
        'TATACONSUM.NS', 'UPL.NS', 'VEDL.NS', 'ZOMATO.NS', 'IRCTC.NS',
        'ADANIGREEN.NS', 'TATAPOWER.NS', 'PNB.NS', 'BANKBARODA.NS', 'CANBK.NS',
        'SAIL.NS', 'NMDC.NS', 'RECLTD.NS', 'PFC.NS', 'MOTHERSON.NS',
        'PIIND.NS', 'DABUR.NS', 'GODREJCP.NS', 'MARICO.NS', 'PAGEIND.NS',
        'HAVELLS.NS', 'TORNTPHARM.NS', 'GAIL.NS', 'SIEMENS.NS', 'ABB.NS',
        'BOSCHLTD.NS', 'JUBLFOOD.NS', 'DIXON.NS', 'TRENT.NS', 'DMART.NS',
        'NAUKRI.NS', 'ZYDUSLIFE.NS', 'BIOCON.NS', 'LUPIN.NS', 'ALKEM.NS'
    ]

def check_stock_criteria(symbol):
    """Check if stock meets the OPTIMIZED filtering criteria"""
    try:
        stock = yf.Ticker(symbol)
        
        # Get daily and weekly data
        daily_df = stock.history(period='2y', interval='1d')
        weekly_df = stock.history(period='2y', interval='1wk')
        
        if len(daily_df) < 250 or len(weekly_df) < 60:
            return None
        
        # === WEEKLY INDICATORS ===
        latest_week = weekly_df.iloc[-1]
        weekly_close = latest_week['Close']
        
        # Calculate Weekly RSI(14)
        weekly_close_prices = weekly_df['Close'].values
        weekly_rsi_values = calculate_rsi(weekly_close_prices, 14)
        current_weekly_rsi = weekly_rsi_values[-1]
        
        # Calculate Weekly EMA(20) and EMA(50)
        weekly_ema_20 = calculate_ema(weekly_close_prices, 20)
        weekly_ema_50 = calculate_ema(weekly_close_prices, 50)
        current_ema_20 = weekly_ema_20[-1]
        current_ema_50 = weekly_ema_50[-1]
        
        # Calculate Weekly ATR(14)
        weekly_high = weekly_df['High'].values
        weekly_low = weekly_df['Low'].values
        weekly_close_arr = weekly_df['Close'].values
        weekly_atr = calculate_atr(weekly_high, weekly_low, weekly_close_arr, 14)
        current_weekly_atr = weekly_atr[-1]
        
        # === DAILY VOLUME ===
        latest_daily = daily_df.iloc[-1]
        daily_volume_20_avg = daily_df['Volume'][-20:].mean()
        current_daily_volume = latest_daily['Volume']
        
        # Calculate metrics for output
        prev_week = weekly_df.iloc[-2]
        week_52_high = daily_df['High'][-252:].max()
        week_52_low = daily_df['Low'][-252:].min()
        pct_change = ((weekly_close - prev_week['Close']) / prev_week['Close']) * 100
        rel_volume = current_daily_volume / daily_volume_20_avg if daily_volume_20_avg > 0 else 0
        
        # === APPLY OPTIMIZED FILTERS ===
        condition1 = current_ema_20 > current_ema_50
        condition2 = weekly_close > current_ema_20
        condition3 = 50 <= current_weekly_rsi <= 65
        condition4 = current_daily_volume > (daily_volume_20_avg * 1.5)
        condition5 = current_weekly_atr > (weekly_close * 0.01)
        
        if condition1 and condition2 and condition3 and condition4 and condition5:
            # Calculate score for ranking
            score = 0
            
            # RSI score (optimal at 57.5)
            rsi_optimal = 57.5
            rsi_score = max(0, 100 - abs(current_weekly_rsi - rsi_optimal) * 5)
            score += rsi_score * 0.25
            
            # Trend strength
            trend_strength = ((weekly_close - current_ema_20) / current_ema_20) * 100
            trend_score = min(100, trend_strength * 20)
            score += trend_score * 0.20
            
            # EMA separation
            ema_separation = ((current_ema_20 - current_ema_50) / current_ema_50) * 100
            ema_score = min(100, ema_separation * 10)
            score += ema_score * 0.20
            
            # Relative volume
            vol_score = min(100, (rel_volume / 5) * 100)
            score += vol_score * 0.20
            
            # Weekly momentum
            momentum_score = min(100, max(0, pct_change * 10))
            score += momentum_score * 0.15
            
            # Extract stock info
            stock_name = stock.info.get('longName', symbol.split('.')[0])
            clean_symbol = symbol.split('.')[0]
            exchange = 'NSE' if '.NS' in symbol else 'BSE'
            
            return {
                'Stock Name': stock_name,
                'Symbol': clean_symbol,
                'Links': f"https://finance.yahoo.com/quote/{symbol}",
                'Exchange': exchange,
                '%Chg': round(pct_change, 2),
                'Price': round(weekly_close, 2),
                '52w_high': round(week_52_high, 2),
                '52w_low': round(week_52_low, 2),
                'Volume': int(current_daily_volume),
                'AvgVol20': int(daily_volume_20_avg),
                'Rel Volume': round(rel_volume, 2),
                'Score': round(score, 2)
            }
    except:
        return None

def main():
   # print("=" * 80)
   # print("COMPREHENSIVE NSE/BSE STOCK SCREENER - WEEKLY SWING TRADING")
   # print("=" * 80)
   # print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
   # print("=" * 80)
   # print("\n✓ Optimized Filter Criteria:")
   # print("  1. Weekly EMA(20) > Weekly EMA(50) - Confirmed uptrend")
   # print("  2. Weekly close > Weekly EMA(20) - Price above trend")
   # print("  3. Weekly RSI(14) between 50-65 - Strong but not overbought")
   # print("  4. Daily volume > 1.5x 20-day avg - Recent liquidity")
   # print("  5. Weekly ATR(14) > 1% of close - Adequate volatility")
   # print("=" * 80)
    
    # Fetch all NSE symbols
    symbols = fetch_all_nse_symbols()
    
   # print(f"\nAnalyzing {len(symbols)} stocks...")
   # print("This may take 10-30 minutes depending on your internet speed...")
   # print("=" * 80)
    
    results = []
    processed = 0
    
    # Use ThreadPoolExecutor for parallel processing
    with ThreadPoolExecutor(max_workers=20) as executor:
        future_to_symbol = {executor.submit(check_stock_criteria, symbol): symbol 
                           for symbol in symbols}
        
        for future in as_completed(future_to_symbol):
            processed += 1
            symbol = future_to_symbol[future]
            
           # if processed % 50 == 0:
            #    print(f"Progress: {processed}/{len(symbols)} stocks processed ({processed*100//len(symbols)}%)")
            
            try:
                result = future.result()
                if result:
                    results.append(result)
                   # print(f"✓ MATCH FOUND: {result['Symbol']} - Score: {result['Score']}")
            except:
                pass
    
    # Create DataFrame and export to Excel
   # print("\n" + "=" * 80)
  #  print("PROCESSING RESULTS...")
   # print("=" * 80)
    
    if results:
        df = pd.DataFrame(results)
        df = df[['Stock Name', 'Symbol', 'Links', 'Exchange', '%Chg', 'Price', 
                '52w_high', '52w_low', 'Volume', 'AvgVol20', 'Rel Volume', 'Score']]
        
        # Sort by Score (BEST PICKS AT TOP)
        df = df.sort_values('Score', ascending=False)
        df = df.reset_index(drop=True)
        df.index = df.index + 1
        
        # Export to Excel
        filename = f'weekly_swing_screener.xlsx'
        df.to_excel(filename, index=True, index_label='Rank', engine='openpyxl')
        
        json_data = df.to_dict(orient="records")

        output = {
            "count": len(json_data),
            "stocks": json_data
        }

        # Return JSON string
        print(json.dumps(output, indent=2))
     

if __name__ == "__main__":
    main()
    
