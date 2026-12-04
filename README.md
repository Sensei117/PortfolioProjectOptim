# PortfolioProjectOptim
Best portfolio selection for Markowitz problem using CVXPY

## Changes with respect to the provided code

- **pandas >= 3.** The provided code was written for pandas 2: with pandas >= 3, `download_finance_data` raises a `KeyError` (integer indexing `qq[ii]` of a date-indexed Series is no longer positional). The script uses a corrected copy (`qq.iloc[ii]`), which works with both pandas 2 and pandas >= 3.


- **Tickers no longer available on Yahoo Finance.** Two tickers of the provided list can no longer be downloaded (December 2026):
  - `MMC` (Marsh McLennan) trades as `MRSH` since January 14, 2026: it is replaced by `MRSH`;
  - `SEE` (Sealed Air) was taken private by CD&R and delisted from the NYSE in April 2026: it is removed.

  22 assets remain, so portfolios of up to 20 assets can still be built. For n <= 10 the selected assets are unchanged; for larger n the selection differs slightly from the subject (MRSH is sorted after MO, SEE is missing).
