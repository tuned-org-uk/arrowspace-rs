//! Reproduce the stability and residual experiments (#239, #233).

use arrowspace::builder::ArrowSpaceBuilder;
use arrowspace::core::{ArrowItem, ArrowSpace};
use arrowspace::error::ArrowSpaceError;
use arrowspace::graph::GraphLaplacian;
use arrowspace::search::margin::cosine_margin;
use ordered_float::OrderedFloat;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::time::Instant;

type Hits = Vec<(usize, f64)>;

fn bits(hits: Hits) -> Vec<(usize, u64)> {
    hits.into_iter().map(|(i, s)| (i, s.to_bits())).collect()
}

#[derive(Clone, Copy)]
enum Mode {
    Spectral,
    Residual,
}

struct Scan {
    hits: Hits,
    exact: usize,
}

struct Row {
    norm: f64,
    upper_norm: f64,
    centre: usize,
    radius: f64,
}

// A borrow prevents use after append. Only the example owns auxiliaries.
struct Bounds<'a> {
    space: &'a ArrowSpace,
    centres: Vec<ArrowItem>,
    rows: Vec<Row>,
}

// For |coordinate| <= 4 and d <= 4096, each product error is <= 16 eps,
// and each addition error <= 32 d eps (absolute, including underflow).
fn dot_error(d: usize) -> f64 {
    64. * (d * d) as f64 * f64::EPSILON
}

fn supported(v: &[f64]) -> bool {
    v.len() <= 4096 && v.iter().all(|x| x.abs() <= 4.)
}

fn norm_upper(v: &ArrowItem) -> f64 {
    if !supported(&v.item) {
        return f64::INFINITY;
    }
    (v.dot(v) + dot_error(v.len())).next_up().sqrt().next_up()
}

fn radius(x: &ArrowItem, c: &ArrowItem) -> f64 {
    x.item
        .iter()
        .zip(&c.item)
        .fold(0., |sum, (a, b)| {
            let delta = (a - b).abs().next_up();
            (sum + (delta * delta).next_up()).next_up()
        })
        .sqrt()
        .next_up()
}

impl<'a> Bounds<'a> {
    fn new(space: &'a ArrowSpace) -> Self {
        let mut ids: Vec<_> = (0..space.nitems).collect();
        let (selected, _) = ids.partial_shuffle(
            &mut rand::rngs::StdRng::seed_from_u64(3407),
            8.min(space.nitems),
        );
        let centres: Vec<_> = selected
            .iter()
            .map(|&i| space.get_item(i))
            .filter(|c| supported(&c.item))
            .collect();
        let rows = (0..space.nitems)
            .map(|i| {
                let x = space.get_item(i);
                let (centre, radius) = centres
                    .iter()
                    .enumerate()
                    .map(|(j, c)| (j, radius(&x, c)))
                    .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
                    .unwrap_or((0, f64::INFINITY));
                Row {
                    norm: ArrowItem::norm(&x.item),
                    upper_norm: norm_upper(&x),
                    centre,
                    radius,
                }
            })
            .collect();
        Self {
            space,
            centres,
            rows,
        }
    }

    fn search(
        &self,
        q: &ArrowItem,
        k: usize,
        alpha: f64,
        mode: Mode,
        verify: bool,
    ) -> Result<Scan, ArrowSpaceError> {
        let space = self.space;
        if q.lambda == 0.
            || q.len() != space.nfeatures
            || !supported(&q.item)
            || !(0.0..=1.).contains(&alpha)
            || !q.lambda.is_finite()
        {
            return space.try_search_lambda_aware(q, k, alpha).map(|hits| Scan {
                hits,
                exact: space.nitems,
            });
        }
        let k = k.min(space.nitems);
        if k == 0 {
            return Ok(Scan {
                hits: vec![],
                exact: 0,
            });
        }
        let norm = ArrowItem::norm(&q.item);
        let upper_norm = norm_upper(q);
        let error = dot_error(q.len());
        let dots: Vec<_> = match mode {
            Mode::Spectral => vec![],
            Mode::Residual => self
                .centres
                .iter()
                .map(|c| (q.dot(c) + error).next_up())
                .collect(),
        };
        // Worst first: lowest score, then highest ID. OrderedFloat treats
        // signed zeros as tied, like the reference stable sort.
        let mut heap = BinaryHeap::with_capacity(k);
        let mut exact = 0;
        for (i, row) in self.rows.iter().enumerate() {
            let denom = norm * row.norm;
            let mut dot = (upper_norm * row.upper_norm).next_up();
            if let Some(&centre) = dots.get(row.centre) {
                dot = dot.min((centre + (upper_norm * row.radius).next_up()).next_up());
            }
            let cos = if denom == 0. {
                0.
            } else {
                (dot + error).next_up() / denom
            };
            let lambda = q.lambda_component_similarity(&ArrowItem::new(&[], space.lambdas[i]));
            let bound = alpha * cos + (1. - alpha) * lambda;
            let reject = row.upper_norm.is_finite()
                && bound.is_finite()
                && heap.len() == k
                && heap
                    .peek()
                    .is_some_and(|&Reverse((OrderedFloat(score), _))| bound < score);
            if reject && !verify {
                continue;
            }
            let score = q.lambda_similarity(&space.get_item(i), alpha);
            if verify && bound.is_finite() && row.upper_norm.is_finite() {
                assert!(score <= bound, "row {i}: {score} > {bound}");
            }
            if reject {
                continue;
            }
            exact += 1;
            let entry = Reverse((OrderedFloat(score), Reverse(i)));
            if heap.len() < k {
                heap.push(entry);
            } else if let Some(mut worst) = heap.peek_mut()
                && entry < *worst
            {
                *worst = entry;
            }
        }
        let hits = heap
            .into_sorted_vec()
            .into_iter()
            .map(|Reverse((OrderedFloat(s), Reverse(i)))| (i, s))
            .collect();
        Ok(Scan { hits, exact })
    }
}

fn build(rows: Vec<Vec<f64>>) -> (ArrowSpace, GraphLaplacian) {
    ArrowSpaceBuilder::new()
        .with_seed(3407)
        .with_lambda_graph(1.31, 25, 15, 2., None)
        .with_sparsity_check(false)
        .with_inline_sampling(None)
        .build(rows)
}

fn synthetic(n: usize) -> Vec<Vec<f64>> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(3407);
    let centres: Vec<Vec<f64>> = (0..8)
        .map(|_| (0..64).map(|_| rng.random_range(-1.0..1.0)).collect())
        .collect();
    (0..n)
        .map(|i| {
            centres[i % 8]
                .iter()
                .map(|x| x + rng.random_range(-0.1..0.1))
                .collect()
        })
        .collect()
}

fn run(name: &str, mut rows: Vec<Vec<f64>>) {
    assert!(
        rows.len() > 32,
        "need training rows and 32 held-out queries"
    );
    let queries = rows.split_off(rows.len() - 32);
    let (space, gl) = build(rows);
    let start = Instant::now();
    let index = Bounds::new(&space);
    let build_time = start.elapsed();
    let bytes = size_of::<Row>() * space.nitems
        + index.centres.len() * (size_of::<ArrowItem>() + 8 * space.nfeatures);
    println!(
        "{name}: {}x{}, {} centres, {:.2} bytes/row, build {build_time:?}",
        space.nitems,
        space.nfeatures,
        index.centres.len(),
        bytes as f64 / space.nitems as f64
    );
    let queries: Vec<_> = queries
        .iter()
        .filter_map(|v| {
            let a = space.try_prepare_query_item(v, &gl).ok()?;
            (a != 0.).then(|| ArrowItem::new(v, a))
        })
        .collect();
    println!("Rejected queries: {}", 32 - queries.len());
    assert!(!queries.is_empty(), "no valid prepared queries");
    let k = 10;
    for alpha in [0., 0.5, 0.9, 1.] {
        let mut samples: [Vec<u128>; 4] = Default::default();
        let mut exact = [0; 2];
        let mut coverage = [0; 4];
        for q in &queries {
            let rank = space.try_search_lambda_aware(q, space.nitems, 1.).unwrap();
            let expected = space.try_search_lambda_aware(q, k, alpha).unwrap();
            let r = cosine_margin(&rank, &space.lambdas, q.lambda, alpha, k).unwrap();
            coverage[0] += r.included;
            coverage[1] += r.excluded;
            coverage[2] += r.uncertain;
            coverage[3] += usize::from(r.set_certified());
            for &(id, _) in &rank[..r.included] {
                assert!(expected.iter().any(|s| s.0 == id));
            }
            for &(id, _) in &rank[space.nitems - r.excluded..] {
                assert!(expected.iter().all(|s| s.0 != id));
            }
            for (i, mode) in [Mode::Spectral, Mode::Residual].into_iter().enumerate() {
                let result = index.search(q, k, alpha, mode, true).unwrap();
                assert_eq!(bits(result.hits), bits(expected.clone()));
                exact[i] += result.exact;
            }
            for rep in 0..5 {
                for offset in 0..4 {
                    let i = (offset + rep) % 4;
                    let start = Instant::now();
                    match i {
                        0 => {
                            std::hint::black_box(
                                space.try_search_lambda_aware(q, k, alpha).unwrap(),
                            );
                        }
                        1 | 2 => {
                            let mode = if i == 1 {
                                Mode::Spectral
                            } else {
                                Mode::Residual
                            };
                            std::hint::black_box(index.search(q, k, alpha, mode, false).unwrap());
                        }
                        _ => {
                            std::hint::black_box(
                                cosine_margin(&rank, &space.lambdas, q.lambda, alpha, k).unwrap(),
                            );
                        }
                    }
                    samples[i].push(start.elapsed().as_nanos());
                }
            }
        }
        let times = samples.map(|mut s| {
            s.sort_unstable();
            (s[s.len() / 2], s[(s.len() * 95).div_ceil(100) - 1])
        });
        println!(
            "alpha={alpha} included/excluded/uncertain/sets={coverage:?} exact={exact:?} median/p95 ns scan/spectral/residual/margin={times:?}"
        );
    }
}

fn main() {
    run("synthetic", synthetic(2080));
    if let Some(path) = std::env::args_os().nth(1) {
        let data = std::fs::read_to_string(path).expect("read fastText .vec");
        let rows = data
            .lines()
            .skip(1)
            .map(|line| {
                line.split_whitespace()
                    .skip(1)
                    .map(|v| v.parse().expect("numeric coordinate"))
                    .collect()
            })
            .collect();
        run("fastText", rows);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_winner_can_lose() {
        let q = ArrowItem::new(&[1., 0.], 1.);
        let first = ArrowItem::new(&[1., 0.], 0.);
        let second = ArrowItem::new(&[3., 4.], 1.);
        assert!(q.cosine_similarity(&first.item) > q.cosine_similarity(&second.item));
        assert!(q.lambda_similarity(&first, 0.5) < q.lambda_similarity(&second, 0.5));
    }

    fn parity(space: &ArrowSpace) {
        let index = Bounds::new(space);
        for q in [
            space.get_item(1),
            ArrowItem::new(&vec![0.; 64], 0.4),
            ArrowItem::new(&vec![-3.; 64], 1.),
            ArrowItem::new(&vec![5.; 64], 0.5),
            ArrowItem::new(&vec![1e-160; 64], 0.5),
            ArrowItem::new(&[], 0.),
            ArrowItem::new(&[], 1.),
        ] {
            for alpha in [0., 0.2, 0.75, 1., -0.1, 1.2] {
                for k in [0, 1, 7, space.nitems, usize::MAX] {
                    let expected = space.try_search_lambda_aware(&q, k, alpha);
                    for mode in [Mode::Spectral, Mode::Residual] {
                        for verify in [true, false] {
                            let actual = index.search(&q, k, alpha, mode, verify).map(|s| s.hits);
                            assert_eq!(actual.map(bits), expected.clone().map(bits));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn every_bound_and_ordered_score_matches_scan() {
        let mut rows = synthetic(64);
        rows[0].fill(0.);
        rows[2] = rows[1].clone();
        rows[3] = rows[1].iter().map(|x| -x).collect();
        let (mut space, _) = build(rows);
        space.lambdas[1] = 0.5;
        space.lambdas[2] = 0.5;
        parity(&space);
    }

    #[cfg(feature = "append")]
    #[test]
    fn rebuild_after_append() {
        use arrowspace::append::AppendDegeneratePolicy;
        let (mut space, gl) = build(synthetic(64));
        space
            .try_append_items(&synthetic(3), &gl, AppendDegeneratePolicy::Error)
            .unwrap();
        parity(&space);
    }
}
