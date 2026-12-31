//! Example 1: Glasfaser-Dämpfungsmodell (ungewichtet / Zero-Cost `Unweighted`).
//!
//! Demonstriert ein 6-Parameter-Modell mit analytischer Jacobi-Matrix, physikalischen
//! Parameter-Schranken (`ParamBound`, z. B. `sigma > 0`) sowie präziser 1D-Brent-Analyse:
//! Transmissionsfenster (`find_min`), OH-Absorptionspeak (`find_max`), Halbwertsbreite
//! (`find_fwhm`) und Low-Loss-Bandgrenzen (`find_all_levels`).
//!
//! Ausführen mit: `cargo run --example optical_fiber`

use cartesius::{GridItem, MultiChart, PointData, Series, SeriesStyle, SingleChart};
use chifit::nalgebra::{DVector, SVector};
use chifit::{FitModel, GenericFitProblem, LevenbergMarquardt, ParamBound};

/// 6-Parameter-Dämpfungsmodell: Rayleigh-Streuung + Linear + Gauß-OH-Peak.
/// Parameter: `[R, m, c, A, mu, sigma]`
struct OpticalFiberModel;

impl FitModel<f64, 6> for OpticalFiberModel {
    fn eval(&self, x: &f64, p: &SVector<f64, 6>) -> f64 {
        let (r_coeff, m, c, amp, mu, sigma) = (p[0], p[1], p[2], p[3], p[4], p[5]);
        let rayleigh = r_coeff / x.powi(4);
        let linear = m * x + c;
        let gauss = amp * (-0.5 * ((x - mu) / sigma).powi(2)).exp();
        rayleigh + linear + gauss
    }

    /// Analytische Jacobi-Zeile für maximale Geschwindigkeit.
    fn jacobian_row(&self, x: &f64, p: &SVector<f64, 6>) -> Option<[f64; 6]> {
        let (amp, mu, sigma) = (p[3], p[4], p[5]);
        if sigma.abs() < f64::EPSILON {
            return None;
        }
        let z = (x - mu) / sigma;
        let exp_term = (-0.5 * z * z).exp();

        Some([
            1.0 / x.powi(4),
            *x,
            1.0,
            exp_term,
            amp * exp_term * (z / sigma),
            amp * exp_term * (z * z / sigma),
        ])
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Synthetische Daten mit Rauschen erzeugen (0.80 µm bis 1.99 µm)
    let num_points = 120;
    let x_vals: Vec<f64> = (0..num_points).map(|i| 0.8 + i as f64 * 0.01).collect();
    let true_params = [0.4, 1.5, 0.2, 3.0, 1.38, 0.05];
    let param_names = [
        "Rayleigh Coeff (R)",
        "Linear Slope (m)  ",
        "Intercept (c)     ",
        "Gaussian Amp (A)  ",
        "Peak Wavelength µ ",
        "Peak Width (σ)    ",
    ];

    let y_vals: Vec<f64> = x_vals
        .iter()
        .map(|&x| {
            let exact = OpticalFiberModel.eval(&x, &SVector::from(true_params));
            exact + (rand::random::<f64>() - 0.5) * 0.3
        })
        .collect();

    // 2. Ungewichtetes Problem mit physikalischen Schranken (`sigma > 0`, `A >= 0`, `R >= 0`)
    let problem = GenericFitProblem::new(
        OpticalFiberModel,
        x_vals,
        DVector::from_vec(y_vals),
        [0.5, 0.5, 0.0, 1.0, 1.4, 0.1],
    )?
    .with_bounds([
        ParamBound::Lower(0.0),         // Rayleigh R >= 0
        ParamBound::Free,               // Steigung m
        ParamBound::Free,               // Offset c
        ParamBound::Lower(0.0),         // Peak-Amplitude A >= 0
        ParamBound::Interval(1.1, 1.7), // OH-Peak im Bereich [1.1, 1.7] µm
        ParamBound::Lower(1e-4),        // Peak-Breite sigma > 0 (verhindert Vorzeichen-Flip)
    ])?;

    let (result, report) = LevenbergMarquardt::new()
        .with_xtol(1e-10)
        .with_patience(100)
        .minimize(problem);

    if !report.termination.was_successful() {
        return Err(format!("LM-Optimierung fehlgeschlagen: {:?}", report.termination).into());
    }

    // 3. Ergebnisse und geschätzte 1-Sigma-Standardfehler ausgeben
    println!("--- Optical Fiber Fit (Unweighted) ---");
    println!("Auswertungen: {}\n", report.number_of_evaluations);

    let stats = result.fit_statistics()?;
    println!(
        "Geschätzte Residualvarianz s^2: {:.5} (dof = {})\n",
        stats.reduced_chi_squared, stats.dof
    );
    for i in 0..6 {
        println!(
            "{}: {:7.4} ± {:.4}  (Erwartet: {:.4})",
            param_names[i],
            result.params()[i],
            stats.std_errors[i],
            true_params[i]
        );
    }

    // 4. Optimales Transmissionsfenster & OH-Absorptionspeak per Grid-Search + Brent bestimmen
    println!("\n--- Physics Results ---");
    if let Some((window_x, window_y)) = result.find_min(1.4, 2.0, 100) {
        println!("Transmission Window: {:.6} µm", window_x);
        println!("Minimum Damping:     {:.6} dB", window_y);
    }
    if let Some((peak_x, peak_y)) = result.find_max(1.2, 1.5, 100) {
        println!("OH Peak Maximum:     {:.6} µm ({:.4} dB)", peak_x, peak_y);
        // Untergrund ohne OH-Peak an der Stelle peak_x als lokale Basislinie für die FWHM:
        let p = result.params();
        let bg_at_peak = p[0] / peak_x.powi(4) + p[1] * peak_x + p[2];
        if let Some(fwhm) = result.find_fwhm(1.2, 1.55, 120, bg_at_peak) {
            println!(
                "OH Peak FWHM:        {:.6} µm ([{:.4}, {:.4}] µm)",
                fwhm.width, fwhm.x_left, fwhm.x_right
            );
        }
    }
    let crossings = result.find_all_levels(3.0, 0.8, 2.0, 200);
    if !crossings.is_empty() {
        println!("3.0-dB Crossings (µm): {:?}", crossings);
    }

    // 5. Plot mit cartesius
    let raw_series = Series::new(
        "Measured",
        SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: None,
        },
    )
    .with_points(result.x().iter().zip(result.y().iter()).map(|(&x, &y)| {
        PointData::new(x as f32, y as f32)
            .with_radius(3)
            .with_color(150, 150, 150)
    }));

    let fit_series = Series::new(
        "Unweighted Fit",
        SeriesStyle::Line {
            width: 3,
            color: Some([255, 0, 0]),
        },
    )
    .with_points((0..300).map(|i| {
        let x = 0.8 + (i as f64 / 300.0) * 1.2;
        PointData::new(x as f32, result.predict(&x) as f32)
            .with_radius(2)
            .with_color(255, 0, 0)
    }));

    let chart = SingleChart::new("Optical Fiber Attenuation (Unweighted)")
        .series(vec![raw_series, fit_series])
        .x_label("Wavelength (µm)")
        .y_label("Damping (dB)")
        .try_with_x_range(0.7, 2.1)?
        .log_scale(true, false)
        .log_keys(Some(vec![0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]), None);

    let _ = cartesius::run_static(
        "Optical Fiber Fit",
        MultiChart::new(vec![GridItem::Chart(chart)]).with_x_space(100),
    );
    Ok(())
}
