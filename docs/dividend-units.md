# Dividend and price units

The sibling dividends pipeline writes `data/` in current-share units using
`metadata/splits.json`; original announced amounts live in `data/raw/`.
For its six explicitly registered tickers, `adj_close` now divides dividends by
the split-adjusted cum-dividend price. A plausibly small yield against an old-unit
price is not evidence that the units match. Unreviewed sources retain legacy
behavior; caller-supplied dividends can select `dividend_basis` explicitly.

GMKN: 915.33 RUB for 9M2023 becomes 9.1533 after the 1:100 split. See
https://nornickel.ru/investors/shareholders/dividends/ and
https://ar2024.nornickel.ru/ru/additional-information.html .
TRNFP: 16665.20 RUB for 2022 becomes 166.652 after the 1:100 split; see
https://ptport.ru/investors/for-shareholder/dividends/ .
The source registry also normalizes PLZL, VTBR and IRAO. Tests cover forward and
reverse splits and ISS prices already restated, preventing a second split.

This changes the dividend adjustment only. Prices, volumes and capitalization
are preserved. The registry must be reviewed when the dividend pipeline changes
its unit contract. The 50% plausibility threshold and date rules are unchanged.
