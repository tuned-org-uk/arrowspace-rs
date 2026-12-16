use arrowspace::core::ArrowItem;
use arrowspace::search::margin::{MarginError, cosine_margin};

#[test]
fn adaptive_gap_and_rounding_boundary() {
    let rows = [0., 0.5];
    let check = |gap, a| cosine_margin(&[(0, gap), (1, 0.)], &rows, a, 0.5, 1).unwrap();
    assert!(check(0.75, 0.5).set_certified());
    assert!(!check(0.75, 0.).set_certified()); // uniform width
    for gap in [0.5, 0.5_f64.next_up()] {
        let report = check(gap, 0.5);
        assert_eq!(
            (report.included, report.excluded, report.uncertain),
            (0, 0, 2)
        );
    }
    assert_eq!(check(0.25, 0.5).uncertain, 0);
}

#[test]
fn certifies_only_the_outer_rows_around_a_tie() {
    let rank = [(3, 1.), (1, 0.), (0, 0.), (2, -1.)];
    let r = cosine_margin(&rank, &[0., 1., 0.5, 0.5], 0.5, 0.5, 2).unwrap();
    assert_eq!(
        (r.included, r.excluded, r.undecided, r.uncertain),
        (1, 1, 2, 0)
    );
}

#[test]
fn invalid_inputs_are_not_uncertain_certificates() {
    let rank = [(0, 1.), (1, -1.)];
    for x in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert_eq!(
            cosine_margin(&rank, &[0., 1.], x, 1., 0),
            Err(MarginError::QueryIndex)
        );
        assert_eq!(
            cosine_margin(&rank, &[0., 1.], 1., x, 0),
            Err(MarginError::Alpha)
        );
        assert_eq!(
            cosine_margin(&rank, &[0., x], 1., 1., 0),
            Err(MarginError::RowIndex)
        );
    }
    for bad in [
        &[(0, 1.), (0, 0.)][..],
        &[(2, 1.), (1, 0.)],
        &[(1, 0.), (0, 1.)],
        &[(0, f64::NAN), (1, 0.)],
        &rank[..1],
    ] {
        assert_eq!(
            cosine_margin(bad, &[0., 1.], 1., 1., 1),
            Err(MarginError::Ranking)
        );
    }
    assert!(cosine_margin(&[], &[], 0., 0., 0).unwrap().set_certified());
}

#[test]
fn certificates_agree_with_every_ordered_blend() {
    let vectors = [[-1., 0.], [0., 0.], [1., 1.], [1., 1.], [1., 0.]];
    for a in [0., 0.25, 0.5, 1.] {
        let q = ArrowItem::new(&[1., 0.], a);
        let mut rank: Vec<_> = vectors
            .iter()
            .enumerate()
            .map(|(i, v)| (i, q.cosine_similarity(v)))
            .collect();
        rank.sort_by(|a, b| b.1.total_cmp(&a.1));
        for mask in 0..3usize.pow(5) {
            let rows =
                std::array::from_fn::<_, 5, _>(|i| ((mask / 3usize.pow(i as u32)) % 3) as f64 / 2.);
            for alpha in [0., 0.25, 0.5, 0.8, 1.] {
                let mut scores: Vec<_> = vectors
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (i, q.lambda_similarity(&ArrowItem::new(v, rows[i]), alpha)))
                    .collect();
                scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                for k in 0..=6 {
                    let r = cosine_margin(&rank, &rows, a, alpha, k).unwrap();
                    let top = &scores[..k.min(rows.len())];
                    assert!(
                        rank[..r.included]
                            .iter()
                            .all(|(id, _)| top.iter().any(|s| s.0 == *id))
                    );
                    assert!(
                        rank[rows.len() - r.excluded..]
                            .iter()
                            .all(|(id, _)| top.iter().all(|s| s.0 != *id))
                    );
                    assert_eq!(r.included + r.excluded + r.undecided, rows.len());
                    assert!(r.uncertain <= r.undecided);
                    if k == 0 || k >= rows.len() {
                        assert!(r.set_certified());
                    } else if alpha == 0. || k == 2 {
                        assert!(!r.set_certified());
                    } else if alpha == 1. {
                        assert!(r.set_certified());
                    }
                }
            }
        }
    }
}
