# Multiple payments on one record date

The dividend adjustment now sums payments sharing a record date before applying
`1 - D / P`. Previously it multiplied their separate factors, understating total
return. Example: two payments of 10 and 20 at a cum-dividend price of 100 must
produce a factor of 0.70, not 0.72. LKOH has two distributions (256 and 537)
on 2022-12-21 in the shared dividend source.

The existing ex-date, split basis, future-date exclusion and 50% plausibility
threshold remain applicable to the combined cash flow. This does not resolve
differences between adjusted-price returns and an exchange total-return index,
or establish that all dividend dates and amounts in the source are correct.
