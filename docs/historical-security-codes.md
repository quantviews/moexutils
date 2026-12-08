# Historical security codes

`metadata/history_codes.csv` restores ten ISS histories before the code transition
on 2011-11-21. Old and current security cards have matching ISINs; ordinary and
preferred issues remain separate. IUES/IRAO has a later registration-number change
and a 2015 consolidation, handled by the existing split registry, not by rescaling
prices at the code transition. OGK4/EONR history subsequently maps to UPRO through
the existing rename registry.

`fetch_stock` requests disjoint date intervals and retains original prices and
volumes. The highest-turnover board per day is selected as before. Regular tail
updates do not backfill old gaps: existing installations require an explicit
historical repair or `rebuild=True`. Do not replace current rows with an old snapshot.
Freeze the current snapshot and raw inputs; publish stocks and stocks_adjusted
together with a concurrency check, and preserve the previous released snapshot.

Source: official ISS security cards linked in the registry and daily market
history for 2011-11-18 and 2011-11-21. Frozen JSON evidence and raw quotes belong
in the release audit directory, not Git. This is a quote-history repair; it does
not assert point-in-time validity of the earliest share-count metadata.
