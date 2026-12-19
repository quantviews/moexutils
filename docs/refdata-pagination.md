# Reference Data: reviewed TOTAL mismatch

Since the 2026-11-30 snapshot the public stock Reference Data endpoint advertises
14 more records than it returns. On 2026-11-27 both counts were 5245. On
2026-11-30 the advertised count is 5254, but all public pages contain 5240 unique
securities; on 2026-12-07 the counts are 5243 and 5229. JSON, CSV and XML agree.
The official reference is https://iss.moex.com/iss/reference/557 . A separate
securitieslisting endpoint requires a subscription and is not used as a fallback.

The server-side cause and contents of the 14 unavailable advertised records are
not established. Do not invent these records or call the advertised count
reconciled. This is a reviewed source-count anomaly, not a generic permission to
ignore incomplete responses.

The generic `iss.fetch_pages` remains strict. Only `refdata_pages.fetch` can
accept this exact difference, on dates from 2026-11-30, and only after checking:

- stable integer INDEX/TOTAL/PAGESIZE, page size 1000, full interior pages;
- unique, nonempty security identities and the requested effective date;
- an empty response immediately after the returned range;
- a second full enumeration with overlapping, offset-by-500 page boundaries;
  every field must match within each revision, including the final empty page.
  A different deficit, changing total or schema always stops the load.

## Two revisions observed for 2026-12-18

Repeated live requests during the December 19 investigation returned 5,217
unique securities against TOTAL 5,231. ISS alternated between `updatetime`
04:05:01 and 04:05:02 on the requested date. Accrued interest differed for
687 securities. All other fields matched. The rejected overnight responses
were not archived, so these counts describe the reproduction.

For this cursor anomaly only, mixed revisions trigger a bounded reconstruction.
Each page must carry one timestamp. Exactly two timestamps on the requested
date, one second apart, are allowed. Apart from `updatetime` and `accruedint`,
every field and row position must agree across versions. Each version must
pass both complete enumerations independently, including exact accrued interest
and two separate reads at offset zero. The terminal empty page is rechecked.
An incomplete version, third timestamp, conflicting value within a version or
exhausted request budget stops the load. Only the later complete version is
returned. The receipt includes both timestamps, the selection, request count
and number of interest differences. Downstream change detection is unchanged.

Accepted responses and evidence are retained in
`<MOEX_DATA_ROOT>/reports/refdata-pagination/<date>-<uuid>/responses.json.gz`
and `audit.json`. The receipt explicitly records `advertised_count_reconciled=false`
and `public_response_verified=true`, with both counts and a SHA-256 hash.
A `[SOURCE]` diagnostic remains in the nightly log; it is not misreported as a
missing transport page or a failure of the collector. Consumers requiring
guaranteed coverage of the server's advertised universe must inspect this receipt.
Historical rows are not deleted or filled to make the count match.

If the source repairs TOTAL, the normal strict path is used automatically.
This workaround does not modify dividend calculations or FF_Moex strategies.
