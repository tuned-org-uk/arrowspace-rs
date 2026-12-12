//! Euclidean e-means pilot (Algorithm 1, arXiv:2611.09501).
//! Batch and learning-rate laws follow the Faiss v1.16 CPU recipe.
//! Use native f64 rows and the crate's seeded Rust RNG. Only labels from the
//! last pass are needed: the pilot already computes their closing means.

use rand::{RngExt, SeedableRng, rngs::StdRng, seq::SliceRandom};

const PASSES: usize = 5;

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

/// Split donors sampled without replacement, weighted by their moving mass.
fn revive(centres: &mut [f64], mass: &mut [f64], d: usize, rng: &mut StdRng) {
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
        for j in 0..d {
            let x = centres[donor * d + j];
            let offset = if j % 2 == 0 { 1e-4 } else { -1e-4 };
            centres[donor * d + j] = x * (1.0 - offset);
            centres[child * d + j] = x * (1.0 + offset);
        }
        if centres[donor * d..(donor + 1) * d] == centres[child * d..(child + 1) * d] {
            centres[child * d] = centres[child * d].next_up();
        }
    }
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
    let mut labels = vec![0; n];
    let mut step = 0;
    for _ in 0..PASSES {
        order.shuffle(&mut rng);
        for batch in order.chunks(batch_size) {
            counts.fill(0);
            sums.fill(0.0);
            for &i in batch {
                let row = &rows[i];
                let mut nearest = 0;
                let mut best = f64::INFINITY;
                for (j, centre) in centres.chunks_exact(d).enumerate() {
                    let dist = row.iter().zip(centre).map(|(x, y)| (x - y).powi(2)).sum();
                    if dist < best {
                        best = dist;
                        nearest = j;
                    }
                }
                labels[i] = nearest;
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
            if d > 2 && step % 5 == 0 {
                revive(&mut centres, &mut mass, d, &mut rng);
            }
        }
    }
    log::trace!("e-means pilot: rows={n} k={k} batch={batch_size} updates={step}");
    labels
}
