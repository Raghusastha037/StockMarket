import pandas as pd


def simple_backtest(df, preds_prob, threshold=0.55, transaction_cost=0.0005):
    # df: original dataframe with close prices (aligned with preds_prob index)
    # preds_prob: pandas Series of predicted probabilities, same index
    signal = (preds_prob > threshold).astype(int)

    # Next period returns (aligned so strategy takes position at t and realizes at t+1)
    returns = df['close'].pct_change().shift(-1).reindex(preds_prob.index)

    strat_ret = signal * returns
    # subtract transaction cost when position changes (naive)
    trades = signal.diff().abs()
    strat_ret = strat_ret - trades * transaction_cost

    strat_ret = strat_ret.fillna(0)
    cum_returns = (1 + strat_ret).cumprod()

    results = {
        'strategy_returns': strat_ret,
        'cumulative': cum_returns,
        'total_return': cum_returns.iloc[-1] - 1,
        'daily_sharpe': strat_ret.mean() / strat_ret.std() * (252 ** 0.5)
    }
    return results

if __name__ == '__main__':
    print('Backtest engine module')