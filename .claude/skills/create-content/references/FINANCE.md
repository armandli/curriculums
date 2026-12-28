# Finance and trading lessons

These go in `notebooks/finance/`. The rest of the skill applies unchanged; this adds what is
particular to finance.

## Teach, don't advise

- Explain mechanisms: how a price, risk or strategy works, and when it fails. Never suggest what to
  buy, sell or hold, and never present a strategy as profitable.
- Under the title, add: "For education only, not investment advice."
- Give the losing side the same space as the winning side: drawdowns, tail losses, ruin.

## Data

- Prefer **synthetic data** from a seeded model, labelled as simulated. The reader can then change
  the volatility, drift or correlation, and the right answer is known.
- Use real market data only if its license allows republishing. Name the source and dates, and put
  a small sample inside the notebook. Most free price feeds, including Yahoo Finance through
  `yfinance`, don't clearly allow it, and live requests often fail in the browser.
- Use invented companies and round numbers. Never use anyone's real accounts, trades or statements.

## Get it right

- State the assumptions beside the result (no arbitrage, constant volatility, no costs, continuous
  trading), then let the reader **break one** and see what goes wrong.
- State units and conventions: per year or per day, simple or log returns, compounding, day count,
  clean or dirty price, and who pays whom.
- Check pricing code against a second method: closed form against simulation, put-call parity, a
  limiting case, or cash flows discounted by hand.
- For backtests: trade only on information available at that moment, include costs and slippage,
  keep out-of-sample data, and say how many variants were tried. A good lesson lets the reader
  cause look-ahead bias or overfitting and watch the fake profit appear.
- Rules, tax and market structure vary by country and change. Name the market and date, or leave
  them out.
- Explain jargon the first time (long, short, spread, basis point), with a refresher if a whole
  lesson rests on it.

## Ideas for interaction

| Topic | Reader does | Sees |
| --- | --- | --- |
| Option payoff | stacks calls and puts, drags strikes | the combined payoff bends at each strike |
| Option pricing | steps through a binomial tree | the hedge replicates the payoff at every node |
| Bond price and yield | drags the yield | each discounted cash flow shrinks; the curve shows convexity |
| Diversification | drags correlation and weights | portfolio risk falls below that of either asset |
| Order book | submits market and limit orders | the queue empties, the spread moves, slippage appears |
| Position sizing | sets the bet fraction | many simulated paths: growth peaks, then ruin |
| Overfitting | tries more random strategies | the best backtest improves while live results don't |

`modist` distributions suit return and risk assumptions, `PlaySlider` suits price paths, and an
order book or a binomial tree deserves a custom widget.
