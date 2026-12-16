# Research notes

## Search bounds

### Membership after cosine ranking (#239)

For a prepared query index $$a$$ and weight $$\alpha$$ in the unit interval,
the largest possible difference between two proximity contributions is

$$
W=(1-\alpha)\max(a,1-a).
$$

To certify a cosine top-k row, compare its weighted cosine against the
first row outside the set. To exclude an outsider, compare the last insider
against it. The difference must exceed $$W$$. For example, at the midpoint
with weight 0.5, a cosine gap of 0.75 gives 0.375 against 0.25. The uniform
width of 0.5 would fail. Equality can produce a tie.

`cosine_margin` takes the supplied binary64 cosines as given. It rounds
the worst insider score down and the best outsider score up at each
operation, including the subtraction for proximity. This assumes IEEE
round-to-nearest, gradual underflow and the separate operations in
`ArrowItem::lambda_similarity`. Overlap leaves the row undecided. The
`uncertain` count identifies threshold comparisons where rounding could
matter, including equality at interior weights. At weight 1 the comparison
is exact; tied cosines do not certify membership. At weight 0 only
cardinality can certify a set. A zero query index is a valid mathematical
endpoint, but the scan rejects it. Count rejected queries separately.

### Residual experiment (#233)

The example borrows the index and selects eight stored rows as centres
with seed 3407. Each row keeps its nearest centre ID, residual norm upper
bound and two norms. Rebuild after append. For row $$x$$ and centre $$c$$,
the residual pass uses the smaller of two dot product bounds:

$$
q^\top x \le \min(\|q\|\|x\|,\;q^\top c+\|q\|\|x-c\|).
$$

The spectral baseline uses only the first bound. Both use the actual
spectral proximity. They reject a row only below the kth exact score,
with distinct IDs and ties kept in original row order.

The stored coordinates define the inputs, so no centre conversion is
needed. For dimension $$d\le4096$$ and absolute coordinates at most 4,
products have magnitude at most 16. Partial sums stay below $$32d$$.
With binary64 machine epsilon $$\epsilon$$, each product and addition has
absolute error at most $$16\epsilon$$ and $$32d\epsilon$$ respectively.
The allowance $$64d^2\epsilon$$ covers both, including subnormals. Add it
to squared norms before square root, to centre dots, and again to bound
the scan's rounded row dot. Residual subtraction, absolute magnitude,
squaring, accumulation, square root and bound arithmetic round outwards.
Division uses the same positive rounded denominator as the scan (zero
gives cosine zero). Division and the unchanged blend are monotone with
these weights. Unsupported inputs or non-finite bounds bypass rejection.

### Reproduction

```sh
cargo test --features append --test cosine_margin --example search_bounds
curl -fsSL https://raw.githubusercontent.com/piskvorky/gensim/4.3.3/gensim/test/test_data/lee_fasttext.vec -o target/lee.vec
cargo run --release --example search_bounds -- target/lee.vec
```

The second input is the public Gensim fastText fixture. Omit the path for
synthetic data only. Each corpus holds out the last 32 queries and uses
top 10. Before timing, the example checks every applicable upper bound,
ordered IDs and score bits against the full scan, and each certificate
against the scan's membership. Five paired rounds per query rotate the
measurement order. Search times include lookups and selection after query
preparation. The margin column measures only validation and diagnosis
given a complete ranking. It saves no cosine evaluations.

### Coverage

Rows below are totals over 32 queries. The full scan scores 65,536 rows
on synthetic data and 55,360 on fastText per weight. The last two columns
count rows requiring exact scoring in each experimental pass. No query
was rejected and no comparison was numerically uncertain. Only weight 1
certified entire sets (all 32 in each corpus).

| Corpus | Weight | Certified in | Certified out | Spectral exact | Residual exact |
|---|---:|---:|---:|---:|---:|
| Synthetic | 0 | 0 | 0 | 2020 | 2020 |
| Synthetic | 0.5 | 0 | 33688 | 27646 | 19049 |
| Synthetic | 0.9 | 0 | 57344 | 30518 | 21103 |
| Synthetic | 1 | 320 | 65216 | 65536 | 37541 |
| fastText | 0 | 0 | 0 | 2049 | 2049 |
| fastText | 0.5 | 0 | 80 | 45826 | 41906 |
| fastText | 0.9 | 0 | 44066 | 54918 | 50755 |
| fastText | 1 | 320 | 55040 | 55360 | 51220 |

### Cost and decision

One local release run on an Apple M4 Pro, Rust 1.100.1. Median/p95 in
microseconds; concurrent test workloads affected tail latency. Both
experimental passes share the same auxiliary storage. Building it took
3.77 ms and 34.12 bytes/row for 2048 by 64 synthetic data, 0.45 ms and
32.52 bytes/row for 1730 by 10 fastText data. This includes centre payloads
but excludes temporary build buffers and allocator overhead. Construction
measures eight residuals per row. Only the residual pass evaluates eight
query-centre dots per query.

| Corpus | Weight | Scan | Spectral | Residual | Margin only |
|---|---:|---:|---:|---:|---:|
| Synthetic | 0 | 614/1228 | 27/55 | 31/69 | 1.8/4.7 |
| Synthetic | 0.5 | 613/8702 | 400/1280 | 252/635 | 8.2/22.2 |
| Synthetic | 0.9 | 614/4102 | 402/943 | 256/639 | 8.0/22.0 |
| Synthetic | 1 | 611/10478 | 607/5156 | 394/974 | 2.7/7.5 |
| fastText | 0 | 155/186 | 13/14 | 16/17 | 1.5/1.5 |
| fastText | 0.5 | 155/370 | 136/305 | 135/306 | 6.9/18.5 |
| fastText | 0.9 | 153/399 | 150/436 | 147/367 | 6.8/18.9 |
| fastText | 1 | 157/366 | 153/379 | 151/1387 | 2.3/6.0 |

Keep the exhaustive scan. All checked results matched, but on fastText
the residual pass saved little median time over the spectral baseline
at interior weights. At zero it added work without saving any dots.
Both experimental passes also replace full sorting with a bounded heap,
so the comparison with the scan cannot isolate the effect of pruning.

## Rayleigh filter-bank coordinates

ArrowSpace computes spectral information from the graph Laplacian. It does not
compute eigenvectors. This keeps the method discrete, sparse, and deterministic.

The λτ scalar compresses one item vector into one bounded spectral value. The
filter bank added in `0.29.0` behind the default-off `filter_banks` feature
keeps more structure. It returns a short vector of Rayleigh band energies for
each item.

For one item vector $$x$$ and Laplacian $$L = D - A$$, the total Rayleigh energy
is:

$$
R(x) = \frac{x^T L x}{x^T x}
$$

For a sparse graph Laplacian this is also the sum of edge energies:

$$
R(x) = \frac{\sum_{i < j} w_{ij}(x_i - x_j)^2}{\sum_i x_i^2}
$$

The filter bank partitions these sparse edge-energy contributions into
normalised bands. The bands are non-overlapping and cover the interval
$$[0, 1]$$. Therefore the band energies add back to the Rayleigh energy:

$$
\sum_m e_m(x) = R(x)
$$

This is an invariant-compatible substitute for dense spectral projectors. It
keeps the useful property of a filter bank, but it avoids eigensolvers and dense
spectral embeddings.

Use it when a downstream head needs features such as:

$$
[\cos(q, x), e_0(x), e_1(x), e_2(x)]
$$

The query path can also return query-side band energies with
`try_prepare_query_item_with_bands`.
