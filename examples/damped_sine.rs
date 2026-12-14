//! Example 3: Gedämpfte Sinusschwingung (stark nicht-monotone y-Werte)
//! mit `chifit` und `cartesius`-Plot.
//!
//! Modell: `y(t) = A * exp(-gamma * t) * sin(omega * t + phi) + C`
//! - Demonstriert die automatische numerische Jacobi-Matrix für eine oszillierende Kurve.
//! - Bestimmt das globale Maximum (höchster Wellenberg) und Minimum (tiefstes Tal)
//!   der gefitteten Schwingung via `find_max` und `find_min` (Grid-Search + Brent-Verfeinerung).
//!
//! Ausführen mit: `cargo run --example damped_sine`

use cartesius::{GridItem, MultiChart, PointData, Series, SeriesStyle, SingleChart};
use chifit::nalgebra::{DVector, SVector};
use chifit::{FitModel, GenericFitProblem, LevenbergMarquardt};

/// 5-Parameter-Modell für eine gedämpfte Sinusschwingung:
/// `y(t) = A * exp(-gamma * t) * sin(omega * t + phi) + C`
///
/// Parameter-Layout:
/// - `p[0]` (`A`): Anfangsamplitude
/// - `p[1]` (`gamma`): Dämpfungsrate
/// - `p[2]` (`omega`): Kreisfrequenz (rad/s)
/// - `p[3]` (`phi`): Phasenverschiebung (rad)
/// - `p[4]` (`C`): Vertikaler Offset
struct DampedSineModel;

impl FitModel<f64, 5> for DampedSineModel {
    /// Wertet die gedämpfte Schwingung zum Zeitpunkt `t` aus.
    fn eval(&self, t: &f64, p: &SVector<f64, 5>) -> f64 {
        let (amp, gamma, omega, phi, offset) = (p[0], p[1], p[2], p[3], p[4]);
        amp * (-gamma * t).exp() * (omega * t + phi).sin() + offset
    }
    // `jacobian_row` nutzt automatisch die numerische Default-Implementierung
    // (zentrale Finite Differenzen).
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --------------------------------------------------------
    // 1. Synthetische Messdaten erzeugen (t = 0.0 bis 9.9 s)
    // --------------------------------------------------------
    let num_points = 100;
    let true_params = [2.5, 0.35, 3.2, 0.7, 0.5]; // [A, gamma, omega, phi, C]
    let true_vec = SVector::from(true_params);

    let t_vals: Vec<f64> = (0..num_points).map(|i| i as f64 * 0.1).collect();
    let y_vals: Vec<f64> = t_vals
        .iter()
        .map(|&t| {
            let exact = DampedSineModel.eval(&t, &true_vec);
            // Leichtes gleichverteiltes Messrauschen hinzufügen
            exact + (rand::random::<f64>() - 0.5) * 0.15
        })
        .collect();

    // --------------------------------------------------------
    // 2. Ungewichteten Fit ausführen (Zero-Cost `Unweighted`)
    // --------------------------------------------------------
    // Startschätzung: `omega` (p[2]) sollte grob in der Nähe der wahren
    // Frequenz liegen, um lokale Minima zu vermeiden.
    let initial_guess = [2.0, 0.2, 3.0, 0.0, 0.0];

    let problem = GenericFitProblem::new(
        DampedSineModel,
        t_vals,
        DVector::from_vec(y_vals),
        initial_guess,
    )?;

    let (result, report) = LevenbergMarquardt::new()
        .with_xtol(1e-10)
        .with_patience(200)
        .minimize(problem);

    if !report.termination.was_successful() {
        return Err(format!("LM-Optimierung fehlgeschlagen: {:?}", report.termination).into());
    }

    // --------------------------------------------------------
    // 3. Ergebnisse inkl. 1-Sigma-Standardfehler ausgeben
    // --------------------------------------------------------
    let names = [
        "Amplitude A",
        "Dämpfung γ ",
        "Frequenz ω ",
        "Phase φ    ",
        "Offset C   ",
    ];

    println!("--- Damped Sine Fit (Unweighted) ---");
    println!("Auswertungen: {}\n", report.number_of_evaluations);

    let stats = result.fit_statistics()?;
    println!(
        "Geschätzte Residualvarianz s^2: {:.5} (dof = {})\n",
        stats.reduced_chi_squared, stats.dof
    );
    for i in 0..5 {
        println!(
            "{}: {:7.4} ± {:.4}  (Erwartet: {:.4})",
            names[i],
            result.params()[i],
            stats.std_errors[i],
            true_params[i]
        );
    }

    // --------------------------------------------------------
    // 4. Globales Maximum & Minimum per Grid-Search + Brent bestimmen
    // --------------------------------------------------------
    // Da die Schwingung über [0, 10] mehrere lokale Extrema besitzt, lokalisiert
    // der grobe Grid-Search (200 Stützstellen) zuerst das globale Tal/Maximum,
    // bevor Brents Methode die exakte Position verfeinert.
    println!("\n--- Schwingungsextrema in [0.0, 10.0] s ---");
    if let Some((t_max, y_max)) = result.find_max(0.0, 10.0, 200) {
        println!("Globales Maximum: y({:.6} s) = {:+.6}", t_max, y_max);
    }
    if let Some((t_min, y_min)) = result.find_min(0.0, 10.0, 200) {
        println!("Globales Minimum: y({:.6} s) = {:+.6}", t_min, y_min);
    }

    // --------------------------------------------------------
    // 5. Plot mit cartesius erstellen
    // --------------------------------------------------------
    // Gemessene Datenpunkte (grauer Scatter-Plot)
    let raw_series = Series::new(
        "Measured",
        SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: None,
        },
    )
    .with_points(result.x().iter().zip(result.y().iter()).map(|(&t, &y)| {
        PointData::new(t as f32, y as f32)
            .with_radius(3)
            .with_color(140, 140, 140)
    }));

    // Gefittete Kurve dicht gesampelt (400 Punkte) für glatte Darstellung der Oszillation
    let fit_series = Series::new(
        "Damped Sine Fit",
        SeriesStyle::Line {
            width: 3,
            color: Some([0, 180, 90]),
        },
    )
    .with_points((0..400).map(|i| {
        let t = (i as f64 / 400.0) * 10.0;
        PointData::new(t as f32, result.predict(&t) as f32)
            .with_radius(2)
            .with_color(0, 180, 90)
    }));

    let chart = SingleChart::new("Damped Sine Wave Fit (Unweighted)")
        .series(vec![raw_series, fit_series])
        .x_label("Time (s)")
        .y_label("Amplitude")
        .try_with_x_range(-0.2, 10.2)?;

    let _ = cartesius::run_static(
        "Damped Sine Fit",
        MultiChart::new(vec![GridItem::Chart(chart)]).with_x_space(100),
    );
    Ok(())
}
