# MAB Crypto

A test of whether a multi-armed bandit can divide money between simple trading strategies
better than an equal split. **Pretend money only.** There is no exchange account, no keys
and no code that can place an order.

Every day at 00:17 UTC, GitHub fetches Bitcoin and Ethereum prices in pounds from Kraken's
public price list, updates 13 versions side by side and republishes the tracker page.
A missed day is filled in by the next run.

- `practice/` the round so far: tracker page, daily values, trades and prices used
- `config/` the settings, which are locked for the whole round
- `src/` the program, `tests/` its checks, `research/` simulations on made-up markets

No result should be read before 12 weeks, and a leader at that point is often just lucky.
This is research, not financial advice.
