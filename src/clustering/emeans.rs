//! Euclidean e-means pilot (Algorithm 1, arXiv:2611.09501).
//! Batch and learning-rate laws follow the Faiss v1.16 CPU recipe.
//! Score the pilot with one assignment-only scan against the final centres.

use rand::{RngExt, SeedableRng, rngs::StdRng, seq::SliceRandom};

const PASSES: usize = 5;

// Batch and learning-rate coefficients: Faiss v1.16.0, _BATCH_LAWS and _ALPHA_LAW.
// https://github.com/facebookresearch/faiss/blob/v1.16.0/contrib/e_means/base.py#L47-L86
fn recipe(n: usize, k: usize, dimensions: usize) -> (usize, f64) {
    let power_of_two = |x: f64| 2f64.powf(x.max(1.0).log2().round()) as usize;
    let (coefficient, cap) = if dimensions <= 16 {
        (0.00439175, n / 2)
    } else {
        (0.035134, power_of_two(n as f64 / 2.0))
    };
    let passes = PASSES as f64;
    let raw =
        coefficient * (k as f64).powf(0.134749) * (n as f64).powf(0.876473) * passes.powf(0.813344);
    let batch = power_of_two(raw).clamp(1, cap.max(1));
    let alpha = 0.8244
        * (k as f64).powf(-0.4617)
        * (batch as f64).powf(0.9003)
        * (n as f64).powf(-0.4498)
        * passes.powf(-0.1057);
    (batch, alpha.clamp(0.0001, 1.0))
}

/// Scale split offsets to each feature's observed range. Constant features
/// do not move, including columns that are zero throughout a sparse pilot.
fn split_offsets(rows: &[Vec<f64>]) -> Vec<f64> {
    let mut low = rows[0].clone();
    let mut high = low.clone();
    for row in &rows[1..] {
        for ((lo, hi), &x) in low.iter_mut().zip(&mut high).zip(row) {
            *lo = lo.min(x);
            *hi = hi.max(x);
        }
    }
    low.iter()
        .zip(high)
        .enumerate()
        .map(|(j, (&lo, hi))| {
            let delta = hi * 1e-4 - lo * 1e-4;
            if j % 2 == 0 { delta } else { -delta }
        })
        .collect()
}

/// Split donors sampled without replacement, weighted by their moving mass.
fn revive(centres: &mut [f64], mass: &mut [f64], offsets: &[f64], rng: &mut StdRng) {
    let d = offsets.len();
    let cutoff = 0.1 * mass.iter().sum::<f64>() / mass.len() as f64;
    let unused: Vec<_> = (0..mass.len()).filter(|&i| mass[i] < cutoff).collect();
    if unused.is_empty() {
        return;
    }
    let mut donors: Vec<_> = (0..mass.len())
        .filter(|&i| mass[i] >= cutoff)
        .map(|i| {
            let u = rng.random::<f64>().max(f64::MIN_POSITIVE);
            ((-u.ln()) / mass[i], i)
        })
        .collect();
    donors.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    for (child, (_, donor)) in unused.into_iter().zip(donors) {
        mass[donor] *= 0.5;
        mass[child] = mass[donor];
        for (j, offset) in offsets.iter().enumerate() {
            let x = centres[donor * d + j];
            centres[donor * d + j] = x - offset;
            centres[child * d + j] = x + offset;
        }
    }
}

fn nearest_centre(row: &[f64], centres: &[f64]) -> usize {
    let mut nearest = 0;
    let mut best = f64::INFINITY;
    for (j, centre) in centres.chunks_exact(row.len()).enumerate() {
        let dist = row.iter().zip(centre).map(|(x, y)| (x - y).powi(2)).sum();
        if dist < best {
            best = dist;
            nearest = j;
        }
    }
    nearest
}

pub(super) fn labels(rows: &[Vec<f64>], k: usize, seed: u64) -> Vec<usize> {
    let n = rows.len();
    let k = k.min(n);
    let d = rows.first().map_or(0, Vec::len);
    if k <= 1 || d == 0 {
        return vec![0; n];
    }
    let (batch_size, initial_rate) = recipe(n, k, d);
    let total_steps = PASSES * n.div_ceil(batch_size);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<_> = (0..n).collect();
    order.shuffle(&mut rng);
    let mut centres: Vec<f64> = order[..k]
        .iter()
        .flat_map(|&i| rows[i].iter().copied())
        .collect();
    let mut mass = vec![1.0 / 65536.0; k];
    let mut sums = vec![0.0; k * d];
    let mut counts = vec![0usize; k];
    let offsets = (d > 2).then(|| split_offsets(rows));
    let mut step = 0;
    for _ in 0..PASSES {
        order.shuffle(&mut rng);
        for batch in order.chunks(batch_size) {
            counts.fill(0);
            sums.fill(0.0);
            for &i in batch {
                let row = &rows[i];
                let nearest = nearest_centre(row, &centres);
                counts[nearest] += 1;
                for (sum, x) in sums[nearest * d..(nearest + 1) * d].iter_mut().zip(row) {
                    *sum += x;
                }
            }
            let phase = std::f64::consts::PI * step as f64 / total_steps as f64;
            let rate = initial_rate * (0.55 + 0.45 * phase.cos());
            for (j, (centre, sum)) in centres
                .chunks_exact_mut(d)
                .zip(sums.chunks_exact(d))
                .enumerate()
            {
                let count = counts[j] as f64;
                // With a unit step, retain the prior mass of untouched centres.
                if rate != 1.0 || count > 0.0 {
                    mass[j] = (1.0 - rate) * mass[j] + rate * count;
                }
                if count > 0.0 {
                    let weight = rate * count / mass[j];
                    for (x, s) in centre.iter_mut().zip(sum) {
                        *x = (1.0 - weight) * *x + weight * (s / count);
                    }
                }
            }
            step += 1;
            if step % 5 == 0
                && let Some(offsets) = &offsets
            {
                revive(&mut centres, &mut mass, offsets, &mut rng);
            }
        }
    }
    log::trace!("e-means pilot: rows={n} k={k} batch={batch_size} updates={step}");
    rows.iter()
        .map(|row| nearest_centre(row, &centres))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_sparse_rows_get_consistent_labels_even_with_excess_centres() {
        use crate::{builder::ArrowSpaceBuilder, clustering::ClusteringHeuristic};

        let k = 80;
        let seed = 3407;
        let rows: Vec<_> = (0..120)
            .map(|i| {
                let mut row = vec![0.0; 12];
                row[i % 6] = 1.0;
                row
            })
            .collect();
        let repeated: Vec<_> = rows.iter().chain(&rows).cloned().collect();
        // Use the radius pilot's seed so both checks exercise the same fit.
        let partition = labels(&repeated, k, seed + 100000);
        assert_eq!(&partition[..rows.len()], &partition[rows.len()..]);
        let mut counts = vec![0; k];
        for &label in &partition {
            counts[label] += 1;
        }
        assert_eq!(counts.iter().filter(|&&n| n > 0).count(), 6);

        let builder = ArrowSpaceBuilder::new();
        // All six groups have zero within-group variance, and each pair of
        // occupied centres is at squared distance 2. Empty centres must not
        // affect the score or the 0.15 * inter-centre radius fallback.
        assert_eq!(
            builder.calinski_harabasz_score(&repeated, &partition, k),
            0.0
        );
        assert_eq!(
            builder.compute_threshold_from_pilot(&repeated, k, seed),
            0.3
        );
    }

    #[test]
    fn duplicate_observations_straddling_batches_share_a_label() {
        let rows: Vec<_> = (0..100)
            .map(|i| vec![(i % 17) as f64, ((i * 7) % 23) as f64])
            .collect();
        let repeated: Vec<_> = rows.iter().chain(&rows).cloned().collect();
        let partition = labels(&repeated, 7, 3407);
        assert_eq!(&partition[..rows.len()], &partition[rows.len()..]);
    }

    #[test]
    fn zero_donor_splits_at_a_measurable_distance() {
        let mut centres = vec![0.0; 8];
        let mut mass = [2.0, 0.0];
        let offsets = split_offsets(&[vec![0.0; 4], vec![0.0, 5.0, 0.0, 0.0]]);
        revive(
            &mut centres,
            &mut mass,
            &offsets,
            &mut StdRng::seed_from_u64(3407),
        );
        let distance: f64 = (0..4).map(|j| (centres[j] - centres[4 + j]).powi(2)).sum();
        assert!(distance > 1e-10);
        assert_eq!(mass, [1.0, 1.0]);
        assert_ne!(
            nearest_centre(&[0.0, 5.0, 0.0, 0.0], &centres),
            nearest_centre(&[0.0, -5.0, 0.0, 0.0], &centres)
        );
    }

    #[test]
    fn recipe_handles_small_samples_and_dimension_boundary() {
        assert_eq!(recipe(1, 1, 16).0, 1);
        assert_eq!(recipe(2, 2, 17).0, 1);
        assert_eq!(recipe(1000, 10, 16).0, 8);
        assert_eq!(recipe(1000, 10, 17).0, 64);
        assert_eq!(recipe(1000, 1, 17).1, 1.0);
    }

    #[test]
    fn separable_partition_agrees_with_lloyd_up_to_label_permutation() {
        let rows: Vec<_> = (0..90)
            .map(|i| vec![(i % 3) as f64 * 10.0 + i as f64 / 1000.0])
            .collect();
        let em = labels(&rows, 3, 3407);
        let km = super::super::kmeans_lloyd(&rows, 3, 20, 3407);
        for i in 0..rows.len() {
            for j in 0..i {
                assert_eq!(em[i] == em[j], i % 3 == j % 3);
                assert_eq!(em[i] == em[j], km[i] == km[j]);
            }
        }
    }
}
