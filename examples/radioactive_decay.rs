//! Example 2: Radioaktiver Zerfall mit Hintergrundstrahlung (Weighted Least Squares).
//!
//! Modell: `N(t) = N0 * exp(-lambda * t) + B`
//! - Nutzt die **automatische numerische Jacobi-Matrix** aus `FitModel`.
//! - Nutzt **Weighted Least Squares** mit Poisson-Zählunsicherheit `sigma_i = sqrt(N_i)`
//!   sowie einem bewusst gestörten Messpunkt (Ausreißer mit großem `sigma_i`).
//! - Liest nach dem Fit die gespeicherten Daten und Unsicherheiten via `result.x()`,
//!   `result.y()` und `result.inv_sigmas()` ohne `.clone()` für Diagnose und Plot aus.
//!
//! Ausführen mit: `cargo run --example radioactive_decay`

use cartesius::{GridItem, MultiChart, PointData, Series, SeriesStyle, SingleChart};
use chifit::nalgebra::{DVector, SVector};
use chifit::{FitModel, GenericFitProblem, LevenbergMarquardt};

/// 3-Parameter-Zerfallsmodell: `N(t) = N0 * exp(-lambda * t) + B`
///
/// Parameter-Layout: `[N0, lambda, B]`
struct RadioactiveDecayModel;

impl FitModel<f64, 3> for RadioactiveDecayModel {
    /// Wertet die erwartete Zählrate zum Zeitpunkt `t` aus.
    fn eval(&self, t: &f64, p: &SVector<f64, 3>) -> f64 {
        let (n0, lambda, background) = (p[0], p[1], p[2]);
        n0 * (-lambda * t).exp() + background
    }
    // `jacobian_row` wird bewusst NICHT implementiert -> nutzt zentrale Finite Differenzen.
}

/// Einfache Box-Muller-Transformation für standardnormalverteiltes Rauschen `N(0, 1)`.
fn rand_normal() -> f64 {
    let u1 = rand::random::<f64>().max(f64::EPSILON);
    let u2 = rand::random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn main() {
    // --------------------------------------------------------
    // 1. Synthetische Zählraten über 60 Minuten erzeugen (1 Messung pro Minute)
    // --------------------------------------------------------
    let num_points = 60;
    let t_vals: Vec<f64> = (0..num_points).map(|i| i as f64).collect();

    // Wahre physikalische Parameter:
    // N0 = 1000 Impulse, lambda = 0.0693 / min (t_1/2 = 10.0 min), B = 25 Impulse
    let true_n0 = 1000.0;
    let true_lambda = std::f64::consts::LN_2 / 10.0;
    let true_bg = 25.0;
    let true_params = [true_n0, true_lambda, true_bg];

    let mut counts = Vec::with_capacity(num_points);
    let mut sigmas = Vec::with_capacity(num_points);

    for &t in &t_vals {
        let exact = RadioactiveDecayModel.eval(&t, &SVector::from_column_slice(&true_params));
        // Poisson-Statistik: Varianz == Erwartungswert -> sigma = sqrt(N)
        let sigma = exact.sqrt();
        let noisy = (exact + rand_normal() * sigma).max(1.0);

        counts.push(noisy);
        sigmas.push(noisy.sqrt());
    }

    // Bewusster Messausreißer bei t = 25 min (z. B. Detektor-Glitch)
    // mit bekannt hoher Unsicherheit -> WLS ignoriert diesen Punkt weitgehend.
    counts[25] += 450.0;
    sigmas[25] = 500.0;

    // --------------------------------------------------------
    // 2. Gewichtetes Problem erstellen (`W = Weighted`)
    // --------------------------------------------------------
    // Alle drei Vektoren wandern ohne `.clone()` in `problem` bzw. `result`.
    let problem = GenericFitProblem::new(
        RadioactiveDecayModel,
        t_vals,
        DVector::from_vec(counts),
        [800.0, 0.05, 10.0], // Grobe Startschätzung
    )
    .with_uncertainties(&DVector::from_vec(sigmas))
    .expect("Alle sigma_y Werte müssen endlich und > 0 sein");

    let (result, report) = LevenbergMarquardt::new()
        .with_xtol(1e-10)
        .with_patience(100)
        .minimize(problem);

    assert!(
        report.termination.was_successful(),
        "LM-Optimierung fehlgeschlagen: {:?}",
        report.termination
    );

    // --------------------------------------------------------
    // 3. Ergebnisse, Chi^2 und Halbwertszeit ausgeben
    // --------------------------------------------------------
    println!("--- Radioactive Decay Fit (Weighted Least Squares) ---");
    println!("Auswertungen: {}\n", report.number_of_evaluations);

    let p = result.params();
    if let Ok(stats) = result.fit_statistics() {
        println!(
            "Reduziertes Chi^2: {:.4} (dof = {}, Idealwert ≈ 1.0)\n",
            stats.reduced_chi_squared, stats.dof
        );
        println!(
            "Anfangsaktivität N0 : {:8.2} ± {:6.2}  (Erwartet: {:.2})",
            p[0], stats.std_errors[0], true_n0
        );
        println!(
            "Zerfallskonstante λ : {:8.5} ± {:6.5}  (Erwartet: {:.5})",
            p[1], stats.std_errors[1], true_lambda
        );
        println!(
            "Hintergrund B       : {:8.2} ± {:6.2}  (Erwartet: {:.2})",
            p[2], stats.std_errors[2], true_bg
        );

        // Gaußsche Fehlerfortpflanzung für t_1/2 = ln(2) / lambda:
        // sigma(t_1/2) = t_1/2 * (sigma(lambda) / lambda)
        let half_life = std::f64::consts::LN_2 / p[1];
        let half_life_err = half_life * (stats.std_errors[1] / p[1]);
        println!(
            "\nHalbwertszeit t_1/2 : {:8.3} ± {:6.3} min (Erwartet: 10.000 min)",
            half_life, half_life_err
        );
    }

    // --------------------------------------------------------
    // 4. Anwendung von `result.inv_sigmas()`: Ausreißer & Pull-Residuen prüfen
    // --------------------------------------------------------
    println!("\n--- Punkte mit hoher Unsicherheit (sigma > 50) ---");
    for ((&t, &y), &inv_s) in result
        .x()
        .iter()
        .zip(result.y().iter())
        .zip(result.inv_sigmas().iter())
    {
        let sigma = 1.0 / inv_s;
        if sigma > 50.0 {
            // Gewichtetes Residuum (Pull): (y - y_fit) / sigma = (y - y_fit) * inv_s
            let pull = (y - result.predict(&t)) * inv_s;
            println!(
                "t = {:4.1} min: y = {:7.1} ± {:5.1} (Pull = {:+.2} sigma)",
                t, y, sigma, pull
            );
        }
    }

    // --------------------------------------------------------
    // 5. Plot mit cartesius (inkl. ±1-Sigma-Band & Ausreißer-Highlight)
    // --------------------------------------------------------
    // Messpunkte einfärben: reguläre Punkte grau, hochunsichere Ausreißer orange
    let raw_series = Series::new(
        "Measured Counts",
        SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: None,
        },
    )
    .with_points(
        result
            .x()
            .iter()
            .zip(result.y().iter())
            .zip(result.inv_sigmas().iter())
            .map(|((&t, &c), &inv_s)| {
                let sigma = 1.0 / inv_s;
                let (r, g, b) = if sigma > 50.0 {
                    (255, 140, 0) // Ausreißer mit großem sigma hervorheben
                } else {
                    (120, 120, 120)
                };
                PointData::new(t as f32, c as f32)
                    .with_radius(if sigma > 50.0 { 5 } else { 3 })
                    .with_color(r, g, b)
            }),
    );

    // Obere (+1 sigma) und untere (-1 sigma) Unsicherheitsgrenze der Messwerte
    let upper_sigma_series = Series::new(
        "+1σ Uncertainty",
        SeriesStyle::Line {
            width: 1,
            color: Some([190, 190, 190]),
        },
    )
    .with_points(
        result
            .x()
            .iter()
            .zip(result.y().iter())
            .zip(result.inv_sigmas().iter())
            .map(|((&t, &c), &inv_s)| {
                let sigma = 1.0 / inv_s;
                PointData::new(t as f32, (c + sigma) as f32).with_color(190, 190, 190)
            }),
    );

    let lower_sigma_series = Series::new(
        "-1σ Uncertainty",
        SeriesStyle::Line {
            width: 1,
            color: Some([190, 190, 190]),
        },
    )
    .with_points(
        result
            .x()
            .iter()
            .zip(result.y().iter())
            .zip(result.inv_sigmas().iter())
            .map(|((&t, &c), &inv_s)| {
                let sigma = 1.0 / inv_s;
                PointData::new(t as f32, (c - sigma) as f32).with_color(190, 190, 190)
            }),
    );

    // Gefittete Zerfallskurve
    let fit_series = Series::new(
        "Weighted Decay Fit",
        SeriesStyle::Line {
            width: 3,
            color: Some([0, 120, 255]),
        },
    )
    .with_points((0..300).map(|i| {
        let t = (i as f64 / 300.0) * 60.0;
        PointData::new(t as f32, result.predict(&t) as f32)
            .with_radius(2)
            .with_color(0, 120, 255)
    }));

    let chart = SingleChart::new("Radioactive Decay (Weighted Least Squares)")
        .series(vec![
            upper_sigma_series,
            lower_sigma_series,
            raw_series,
            fit_series,
        ])
        .x_label("Time (min)")
        .y_label("Counts")
        .try_with_x_range(-2.0, 62.0)
        .unwrap();

    let _ = cartesius::run_static(
        "Radioactive Decay Fit",
        MultiChart::new(vec![GridItem::Chart(chart)]).with_x_space(100),
    );
}